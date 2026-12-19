# M2D-L17 — Wording-Blind Full-Sentence Steering (Early Colon Cascade, Syntactic Frame-Field Parallel Transport, & End-to-End Living-vs-Static Anchors)

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Parent chain:** `M2D-L8` -> `M2D-L9` -> `M2D-L11` -> `M2D-L13` -> `M2D-L14` -> `M2D-L15` -> `M2D-L16` -> **`M2D-L17`**  
**Frozen recipients (two architecturally and tokenizer-distinct first-party Apache-2.0 base model families):**
1. **`Qwen/Qwen2.5-7B`** (`Qwen2ForCausalLM`, BF16, `sdpa`, 28 layers, `d = 3584`, exact pinned revision `d149729398750b98c0af14eb82c78cfe92750796`, primary 75%-depth layer **`cut21`** = `21/28`, multi-layer colon cascade **`[9, 13, 17, 21]`**, early-mid diagnostic **`cut11`**).
2. **`allenai/OLMo-2-1124-7B`** (`Olmo2ForCausalLM`, post-norm + QK-norm, 4T-token `OLMo-mix-1124` + `Dolmino-mix-1124` open training mix, cl100k BPE tokenizer, BF16, `sdpa`, 32 layers, `d = 4096`, exact pinned revision `7df9a82518afdecae4e8c026b27adccc8c1f0032`, primary 75%-depth layer **`cut24`** = `24/32`, multi-layer colon cascade **`[10, 14, 18, 22]`**, early-mid diagnostic **`cut12`**).

**Molecular inputs & end-to-end static anchor control:**
- **Frozen `L8` living manifold & `L16_FRESH` evaluation panel (zero refitting):** Reuses bit-identical `L8` 4,095-anchor living topological manifold (`ref_topo_live`, `l8p_topo_live`, `l8p_topo_fixed`, `ref_desc`, `l8p_desc`, `l8p_group`) and brand-new 900-pair unseen `L16_FRESH` panel (`q16_topo_live`, `q16_topo_fixed`, `q16_desc`, `l16_group`, `l16_cell`; `0/0` overlap with `125,652` historical keys & `78,068` scaffolds across `M2D-L1..L9`) from sealed `M2D-L16` (`molecular_l16.npz` SHA-256 `9b2c40719a85c6671201125a0bb43379e1db0fbcbbdbf12f214805187fb43786`).
- **True end-to-end static (`dK/dt = 0`) topological baseline (`topo_static_e2e`):** Built strictly from the `L8` 4,095-anchor normalized coupling matrix `K_norm` using ONLY its top-256 eigenvectors row-normalized onto $S^{255}$ (`Z0` — zero Coherence Capital L-BFGS anchor settling, zero CLR) plus pure static (`CLR_STEPS = 0`, `dK/dt = 0`) inductive insertion for `l8p_topo_static_e2e` and `q16_topo_static_e2e`. This closes the anchor-sharing caveat of `topo_static_full` in `M2D-L14`–`M2D-L16` by testing living anchor + query dynamics (`topo_live`) directly against end-to-end frozen spectral coordinates (`topo_static_e2e`).

**Regularization & Statistics:** `LAM_DIFF = 0.05` (exact historical continuity), `SEED = 20261221`, `N_BOOT = 9999`, exact matched `batch_size = 60` across all unpatched baselines, 20×-tiled 3-row oracles, and 1,800-molecule arms (`max_tile_copy_spread <= 1e-6`).

---

## 1. Scientific Questions

`M2D-L16` established across both brand-new unseen molecules (`L16_FRESH`) and an independent model family (`OLMo-2-1124-7B`) that causal full-sentence steering succeeds (`70.44%` Qwen, `69.62%` OLMo-2) when the single-token patch is moved to each set's branching stem and recalibrated there, while directly measuring a `58°–85°` 2D subspace rotation between the colon `":"` and primary post-colon stems `a1..b3`. Two central questions remained open:

1. **Wording-blind full-sentence steering (`W1`–`W4`):** Can a frozen bond graph causally steer all eight unmodified unfamiliar full-sentence sets (`a1..b4`, evaluated strictly on the full post-colon sentence window `full_mean_lp` with zero knowledge of `a1..b4` stems or branch positions) via either:
   - **Mechanism 1 — Multi-layer early-to-mid colon cascade (`W1` Qwen `[9, 13, 17, 21]`, `W3` OLMo-2 `[10, 14, 18, 22]`, $\alpha = 0.5$ per layer, zero post-colon edits):** Injecting layer-calibrated zero-mean displacements strictly at `patch_pos = colon` across early-to-late layers so the model's own downstream attention heads can transport ring-position geometry natively into unseen clauses; OR
   - **Mechanism 2 — Wording-blind syntactic frame-field parallel transport (`W2` Qwen `cut21`, `W4` OLMo-2 `cut24`, $\tau = 10.0, \alpha = 0.5$):** Building a purely analytical, gauge-invariant local 2D frame atlas strictly from the colon plus **8 generic held-out chemical prose clauses** (`85` candidate token positions total: `1` colon + `84` post-colon tokens; retained valid entries must pass the calibration-only conditioning criteria `s[0] > 1e-12`, `s[1] > s[0] * 1e-3`, and `rad > 1e-4`, with the colon entry `m = 0` required; programmatically verified for **zero 2-gram overlap** and **zero 3-gram overlap** with `a1..b4` and `example`, zero spatial-answer terms, and zero BPE drift on both tokenizers), routing each post-colon token $t \ge \text{colon}$ of an unseen sentence via centered neutral cosine softmax weights $w_m(t) = \mathrm{softmax}_m(\tau \, \tilde{h}_{\text{neu}}(t)^\top \tilde{k}_m)$, and injecting $\Delta h(t, x_q) = \alpha \sum_m w_m(t) \Delta h^{(m)}(x_q)$ (zero neural networks, zero backpropagation, 100% blind to `a1..b4`).
   - **Explicit ablation (`generic_mean_stream`):** Averages the retained post-colon generic atlas frames (`m >= 1`) into a single constant post-colon displacement vector (`t >= colon + 1`, $\alpha = 0.5$). Because `generic_mean_stream` patches `t >= colon + 1` while `frame_transport` covers `t >= colon`, any diagnostic difference between them reflects both dynamic routing and colon-position coverage rather than dynamic routing alone.
2. **True end-to-end Living (`dK/dt ≠ 0`) vs. Static (`dK/dt = 0`) anchor geometry (`W5`–`W6`):** On the established `Block 3` branch-aligned full-sentence reference (`L16_FRESH`, `Qwen cut21` and `OLMo-2 cut24`), does full Coherence Capital settled anchor + living CLR query geometry (`topo_live`) strictly outperform end-to-end frozen spectral anchor + zero-CLR query geometry (`topo_static_e2e`)?

---

## 2. Generic Held-Out Calibration Atlas & Exact Arm Schedule

### Generic Calibration Clauses (Strictly Disjoint from `a1..b4` & `example`)
Eight generic chemical prose clauses appended after the exact historical `M2D-L14`/`L15`/`L16` neutral and familiar base prefixes:
- Neutral base prefix (`pb_len = 23` tokens in both `Qwen2.5-7B` and `OLMo-2-1124-7B`): `"A disubstituted benzene ring carries a halogen atom and one other substituent.\nRelative ring geometry:"`
- Familiar calibration prefixes (`w ∈ {"ortho", "meta", "para"}`): `"A disubstituted benzene ring carries a halogen atom and one other substituent; the halogen is at the {w} position.\nRelative ring geometry:"`

Clauses appended directly after the prefixes above:
1. `" In this aromatic compound, both functional units rest on"`
2. `" Around this benzene core, paired branches connect to"`
3. `" Along this cyclic frame, each halogen atom joins at"`
4. `" Within this parent skeleton, paired moieties sit upon"`
5. `" Measuring along a carbon cycle, substituted sites span"`
6. `" Looking at this aromatic perimeter, paired atoms link via"`
7. `" Inside this halogenated benzene, paired residues reside at"`
8. `" Over this planar framework, both side elements lie on"`

Programmatically enforced in `prepare.py` and `test_m2d_l17.py`: zero 2-gram overlap and zero 3-gram overlap with any sentence in `a1..b4` or `example`, zero forbidden spatial/answer words, and exact zero-drift tokenization on both `Qwen/Qwen2.5-7B` and `allenai/OLMo-2-1124-7B`.

### Evaluation Sentences (Unmodified `M2D-L9` Full Sentences, 30 Continuations)
Bit-identical to `M2D-L15` / `M2D-L16` `Block 2` & `Block 3` (`a1, a2, a3, a4, b1, b2, b3, b4` primary + `example`, `familiar` controls). All wording-blind arms (`W1`–`W4`, diagnostics) are scored primarily on **`full_mean_lp`** (the entire post-colon sentence `st_full = len(pb_ids)`) with `tail_mean_lp` archived as a secondary diagnostic; end-to-end living-vs-static reference gates (`W5`, `W6`) use the `M2D-L16` `Block 3` `tail_mean_lp` metric (with `full_mean_lp` also archived).

### Schedule (Executed on `L16_FRESH` in Both `Qwen/Qwen2.5-7B` and `allenai/OLMo-2-1124-7B`)
- **Batch-60 matched unpatched baselines** (once per model, verified `block2` vs `block3` `full_mean_lp` diff `<= 1e-6`).
- **Batch-60 matched text-only exact oracles:**
  - Single-layer colon depth sweep: `Qwen cut{4, 7, 11, 14, 18, 21, 24}`, `OLMo-2 cut{4, 8, 12, 16, 20, 24, 28}`.
  - Multi-layer colon cascades: early-mid (`[7,11,15,19]` / `[8,12,16,20]`) and primary (`[9,13,17,21]` / `[10,14,18,22]`) at `alpha = 0.5` and `alpha = 1.0`.
  - Wording-blind `generic_mean_stream` (`alpha = 0.5, 1.0`) and `frame_transport` (`tau = 10.0, alpha = 0.5, 1.0`; `nn1, alpha = 0.5`) at primary 75% depth (`cut21` / `cut24`).
  - `Block 3` branch-aligned reference oracle at primary 75% depth.
- **Geometric alignment diagnostic (`frame_vs_branch_angles`):** At primary 75% depth, exact 2D principal angles $(\theta_1, \theta_2)$ and mean centered 3-site cosines comparing each `a1..b4` set's true branch-aligned 3-site frame against (a) the colon frame and (b) the wording-blind `frame_transport` predicted frame at that set's branch token (plus top-3 atlas weights per branch token).
- **Molecular arms (`L16_FRESH`, 1,800 molecules, `batch_size = 60`):**
  1. **Colon single reference (75% depth):** `topo_live__colon_single` (1 arm).
  2. **Early-mid single-layer colon diagnostic (`cut11` Qwen / `cut12` OLMo-2):** `topo_live__colon_single`, `_swap` (2 arms).
  3. **Primary multi-layer colon cascade (`W1` Qwen `[9,13,17,21]` / `W3` OLMo-2 `[10,14,18,22]`, $\alpha = 0.5$/layer):** `topo_live`, `_swap`, `_shuf_0..3`, `desc_15d` (7 arms).
  4. **Primary wording-blind `frame_transport` (`W2` Qwen `cut21` / `W4` OLMo-2 `cut24`, $\tau = 10.0, \alpha = 0.5$):** `topo_live`, `_swap`, `_shuf_0..3`, `desc_15d`, `topo_static_e2e` (8 arms) + non-gating diagnostics: `frame_transport_a1.0` (`topo_live`, `_swap`), `frame_transport_nn1_a0.5` (`topo_live`), and `generic_mean_stream_a0.5` (`topo_live`, `_swap`) (5 arms).
  5. **End-to-end Living-vs-Static Anchor Reference (`W5` Qwen `cut21` / `W6` OLMo-2 `cut24`, `Block 3` branch-aligned):** `topo_live__branch_single`, `topo_static_e2e__branch_single`, `topo_static_e2e__branch_single_swap`, `topo_static_full__branch_single` (4 arms).

---

## 3. Preflight Parity & Provenance

1. **Exact `0.0` GPU parity (`check_parity_for_layer` + `check_parity_for_cascade`):** Verified BEFORE scoring any molecule on every active layer/cascade for `add_single`, `add_stream`, `add_field` (token-varying tensor intervention), and multi-layer cascade: all zero-error checks must be exact `0.0` (`noop_*`, `tail_vs_full_*`, `prefix`, `before_*`, `head`) and all active checks strictly `> 0.0`.
2. **Batch-shape matching:** All unpatched (`1 × 60`), tiled oracle (`3 × 20 = 60`), and molecular (`1,800 = 30 × 60`) calls execute at exact `batch_size = 60` (`max_tile_copy_spread <= 1e-6`).
3. **Calibration shuffles:** Independent Rademacher `±1` calibration-pair sign flips across the 960 `L8` calibration pairs (deterministic per-tag RNG from `SEED = 20261221`). Note that for `frame_transport`, a single shuffle draws one shared 960-pair sign-flip vector applied consistently across all atlas token positions `m = 0..M-1` (so the null destroys the true molecular-to-site correspondence consistently across the entire field rather than averaging independent noise across tokens!).

---

## 4. Preregistered Decision Gates (6 Gates — Exact 1-to-1 Match with `analyze.py`)

All CIs use 95% whole-pair stratified bootstrap (`N_BOOT = 9999`, `SEED = 20261221`, 9 halogen × contrast cells, `alpha = 0.05`) on `prior_cal` (`score - unpatched`).

| Gate | Target Model / Mechanism / Metric (`L16_FRESH`, `a1..b4`) | Required Checks (ALL must hold for PASS) |
|---|---|---|
| **W1** | `Qwen2.5-7B` · Multi-layer colon cascade `[9,13,17,21]` ($\alpha = 0.5$/layer) · **`full_mean_lp`** | `ind_ci[0] > 0.56`, `ass_ci[0] > 0.60`, all 3 contrasts `ind > 0.50`, `same_choice < 0.75`, `swap_ind < 0.45`, `swap_ass < 0.45`, `(live - swap)_ci[0] > 0.10`, `live_ind > max_shuf_ind`, `live_ass > max_shuf_ass`, `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0`, matched `full_mean_lp` gain over `cut21` colon single `ci[0] > 0.04`, breadth `>= 5/8` sets in `a1..b4` with `ind > 0.55` AND `swap_ind < 0.45` |
| **W2** | `Qwen2.5-7B cut21` · Wording-blind `frame_transport` ($\tau = 10.0, \alpha = 0.5$) · **`full_mean_lp`** | Identical 13 criteria to `W1` on `full_mean_lp` (including matched `full_mean_lp` gain `ci[0] > 0.04` over `cut21` colon single and `>= 5/8` breadth) |
| **W3** | `OLMo-2-7B` · Multi-layer colon cascade `[10,14,18,22]` ($\alpha = 0.5$/layer) · **`full_mean_lp`** | Identical 13 criteria to `W1` on `full_mean_lp` (matched gain over `cut24` colon single `ci[0] > 0.04`, `>= 5/8` breadth) |
| **W4** | `OLMo-2-7B cut24` · Wording-blind `frame_transport` ($\tau = 10.0, \alpha = 0.5$) · **`full_mean_lp`** | Identical 13 criteria to `W1` on `full_mean_lp` (matched gain over `cut24` colon single `ci[0] > 0.04`, `>= 5/8` breadth) |
| **W5** | `Qwen2.5-7B cut21` · `Block 3` branch-aligned `topo_live` vs. `topo_static_e2e` · **`tail_mean_lp`** | `topo_live_ind > 0.65`, `topo_live_ind > topo_static_e2e_ind`, `(topo_live - topo_static_e2e)_ind_ci[0] > 0.0`, `(topo_live - topo_static_e2e)_ass_ci[0] > 0.0` |
| **W6** | `OLMo-2-7B cut24` · `Block 3` branch-aligned `topo_live` vs. `topo_static_e2e` · **`tail_mean_lp`** | Identical 4 criteria to `W5` on `OLMo-2-7B cut24` |

**Explicit non-gating diagnostics:** Full 7-depth colon text-only oracle curves, early-mid single-layer `cut11`/`cut12` colon arms, `frame_transport` vs. `generic_mean_stream` paired difference CI (noting combined routing + colon-coverage difference), `frame_transport` at `alpha = 1.0` and `nn1` ($\tau = \infty$), `topo_static_e2e` on `frame_transport`, `topo_static_full` bridge parity on `Block 3`, `frame_vs_branch_angles` geometric alignment table, `example`/`familiar` controls, and secondary `tail_mean_lp`/`full_sum_lp` readouts (raw `tail_sum_lp` also archived).
