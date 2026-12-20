# M2D-L18 — Norm-Preserving Wording-Blind Frame Transport, Deconfounded Routing-vs-Coverage Factorial, Broader Zero-Halogen Scaffolds, & Free Generation

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Parent chain:** `M2D-L8` -> `M2D-L9` -> `M2D-L11` -> `M2D-L13` -> `M2D-L14` -> `M2D-L15` -> `M2D-L16` -> `M2D-L17` -> **`M2D-L18`**

**Frozen recipients (two architecturally and tokenizer-distinct first-party Apache-2.0 base model families, exact pinned revisions):**
1. **`Qwen/Qwen2.5-7B`** (`Qwen2ForCausalLM`, BF16, `sdpa`, 28 layers, `d = 3584`, revision `d149729398750b98c0af14eb82c78cfe92750796`, 75%-depth layer **`cut21`**).
2. **`allenai/OLMo-2-1124-7B`** (`Olmo2ForCausalLM`, post-norm + QK-norm, cl100k BPE tokenizer, BF16, `sdpa`, 32 layers, `d = 4096`, revision `7df9a82518afdecae4e8c026b27adccc8c1f0032`, 75%-depth layer **`cut24`**).

**Regularization & Statistics:** `LAM_DIFF = 0.05` (exact historical continuity), `TAU_PRIMARY = 10.0`, `ALPHA_PRIMARY = 0.75` (norm-preserved operating scale informed by `M2D-L17` empirical diagnostics), `GAMMA_MAX = 4.0`, `SEED = 20261222`, `N_BOOT = 9999`, exact matched `batch_size = 60` (`max_tile_copy_spread <= 1e-6`).  
**Prior-panel scope note:** `L16_FRESH` was previously evaluated in `M2D-L16`/`M2D-L17` and informed `ALPHA_PRIMARY = 0.75`; accordingly, `L16_FRESH` scoring (`N1`, `N2`, `R1`, `R2`) is treated as exploratory scale-and-mechanism reuse of an archived held-out panel, whereas **`L18_BROADER`** (`B1`, `B2`, 900 brand-new zero-halogen pairs and brand-new site-neutral sentence sets `s1..s8`) and **`FREE_GEN`** (`F1`, `F2`, brand-new closed-loop free generation endpoint) provide strictly fresh generalization tests.

---

## 1. Scientific Questions

1. **Norm-preserving wording-blind frame transport (`N1` Qwen, `N2` OLMo-2 on reused `L16_FRESH`):** Does calibration-only per-token frame norm restoration $\gamma(t) = \min(\bar{r}(t)/\hat{r}(t), 4.0)$ at `alpha = 0.75` clear all 13 wording-blind criteria (including `>= 5/8` breadth across `a1..b4`) in **both** `Qwen2.5-7B` and `OLMo-2-1124-7B`?
2. **Exact norm- and coverage-matched pure dynamic routing (`R1` Qwen, `R2` OLMo-2 on reused `L16_FRESH`):** Holding BOTH token span (`t >= colon + 1`) AND the exact realized per-molecule, per-token L2 norm $\| \Delta h(b, t) \|_2$ identical (to float32 precision `<= 1e-5`) between dynamic routing (`dyn_post_only`) and constant post-colon direction (`const_post_only`), does dynamic token-by-token direction routing strictly beat the constant post-colon direction? Separately, holding post-colon fields bit-identical (`m >= 1`) and toggling ONLY the colon patch (`colon_plus_dyn_post` vs `dyn_post_only`) isolates pure colon-position coverage.
3. **Broader zero-halogen scaffolds (`B1` Qwen, `B2` OLMo-2 on brand-new `L18_BROADER`):** Moving beyond benzene-halogen shifts, can a single unified, halogen-independent, **element-aware** pure-physics 2D molecular graph kernel steer **8 brand-new chemically accurate, site-neutral full-sentence sets (`s1..s8`)** on `900` brand-new zero-halogen isomer pairs spanning **`methyl`** (`-CH3`), **`methoxy`** (`-OCH3`), and **`pyridyl`** (`C5N` heteroaromatic pyridine ring)?
4. **Wording-blind closed-loop free generation (`F1` Qwen, `F2` OLMo-2):** With zero candidate options, zero molecule names, and closed-loop autoregressive `norm_frame_transport` active at every generated token (greedy decoding, `20` tokens), does a frozen 2D molecular graph causally steer the model's freely written English spatial description as evaluated by a locked negation-safe deterministic regex parser?

---

## 2. Mathematical Formulation

### 2.1 Calibration-Only Per-Token Norm-Preserving Frame Transport
Given valid calibration atlas entries $m \in \{0, \dots, M_v - 1\}$ (`m = 0` = colon `":"`, `m >= 1` = post-colon tokens of 8 strictly disjoint generic clauses) with centered 3-site calibration frames $H_c^{(m)} \in \mathbb{R}^{3 \times D}$, orthonormal 2D bases $B_m \in \mathbb{R}^{D \times 2}$, 2D coordinates $Y_m = H_c^{(m)} B_m \in \mathbb{R}^{3 \times 2}$, and local radii $r_m = \frac{1}{3}\sum_{s=1}^3 \|H_{c,s}^{(m)}\|_2$:

For active subset $\mathcal{M}$ (`m >= 0` for `with_colon`; `m >= 1` strictly masked for `post_only`) and neutral pre-cut hidden state $h_{\text{neu}}(t)$:
1. Softmax weights restricted to $\mathcal{M}$: $w_m(t) = \mathrm{softmax}_{j \in \mathcal{M}}(\tau\,\tilde{h}_{\text{neu}}(t)^\top \tilde{k}_j)_m$.
2. Calibration-only norm-restoration scalar (zero query dependence; $\ge 1$ by Minkowski's inequality; exact calibration 3-site radius restoration whenever unclipped):
   $$\bar{r}(t) = \sum_{m \in \mathcal{M}} w_m(t)\, r_m, \quad \hat{r}(t) = \frac{1}{3}\sum_{s=1}^3 \Bigl\|\sum_{m \in \mathcal{M}} w_m(t) H_{c,s}^{(m)}\Bigr\|_2, \quad \gamma(t) = \min\!\left(\frac{\bar{r}(t)}{\max(\hat{r}(t), 10^{-8})},\; 4.0\right).$$
3. Norm-preserved transported displacement (100% local $O(2)$ gauge-invariant, zero neural networks):
   $$\Delta h_{\text{norm}}(t, x_q) = \alpha \cdot \gamma(t) \sum_{m \in \mathcal{M}} w_m(t)\, r_m B_m \hat{u}^{(m)}(x_q).$$

### 2.2 Deconfounded Routing & Pure Colon-Coverage Controls (`L16_FRESH`, `alpha = 0.75`)
1. **`dyn_post_only`** (`t >= colon + 1`, $\mathcal{M} = \{m \ge 1\}$): calibration-only `norm_frame_transport` (`alpha = 0.75`), recording exact realized per-molecule, per-token L2 norms $n_{\text{dyn}}(b, t) = \|\Delta h_{\text{dyn}}(b, t)\|_2$.
2. **`const_post_only`** (`t >= colon + 1`): constant post-colon unit direction $\hat{d}_{\text{pm}}(x_b)$ scaled at EVERY `(b, t)` to the **exact realized norm $n_{\text{dyn}}(b, t)$** of the matched `dyn_post_only` arm (zero vector if $\|\hat{d}_{\text{pm}}\| = 0$). Max realized norm discrepancy `max_{b,t} | ||Δh_dyn|| - ||Δh_const|| | <= 1e-5` is logged and enforced — isolating **pure token-by-token direction routing** with zero norm confound and zero coverage confound.
3. **`colon_plus_dyn_post`** (`t >= colon`): prepends `0.75 * colon_vec(b)` at `t = colon` while keeping every post-colon vector (`t >= colon + 1`) **bit-identical** to `dyn_post_only`. Thus `colon_plus_dyn_post − dyn_post_only` isolates **pure colon-position coverage** without altering post-colon routing, while `dyn_with_colon − colon_plus_dyn_post` compares unified softmax routing across all `m >= 0` (including softmax routing at `t = colon`) against fixed colon injection plus post-colon-only routing.
4. **`const_with_colon`** (`t >= colon`): `0.75 * colon_vec(b)` at `t = colon` plus norm-matched `const_post_only` vectors at `t >= colon + 1`.
5. **`dyn_with_colon`** (`t >= colon`, $\mathcal{M} = \{m \ge 0\}$, primary gates `N1`/`N2`): calibration-only `norm_frame_transport` (`alpha = 0.75`).
6. **Bridge controls:** `colon_single` (`alpha = 1.0`), `raw_ft_a0.5` (exact `M2D-L17` unnormalized `frame_transport`), and `dyn_with_colon_a0.5` (`live`, `label_swap`).

### 2.3 Distinction Between Historical Label-Permutation Control (`label_swap`) and Literal Partner Exchange
- **Contrast-conditioned calibration-label permutation (`topo_live_swap`):** Identical to `M2D-L13`–`M2D-L17` (`swap=True`), this control permutes the calibration site labels `(a, b) -> (b, a)` conditioned on each test pair's contrast `test_group` and runs the resulting inverted regression through the frozen LLM. It tests whether inverting the learned molecular-to-language geometry flips model preferences (the live arm itself remains strictly label-blind).
- **Literal label-blind partner exchange (free generation):** Evaluated directly on `topo_live` generations without consulting `test_group`, measuring the wrong-partner exact-match rate `partner_wrong_exact3` (fraction of molecules whose freely generated label equals their isomer partner's site) alongside the algebraically complementary `1 - live_pair_disc`.

### 2.4 Broader Zero-Halogen Panel (`L18_BROADER`), Element-Aware 2D Graph Kernel, & Chemically Accurate Site-Neutral Sentences (`s1..s8`)
Mined deterministically from all 22 SHA-256 pinned PubChem shards (`experiments/molecular_2d_cross_generalization/sources.json`, hash domain `"M2D-L18/broader/"`):
- **Strict chemical & stereochemical purity:** `0` halogens ($Z \in \{9,17,35,53,85,117\}$), single fragment, `10 <= heavy_atoms <= 50`, `formal_charge == 0`, multiring carbon-skeleton Murcko scaffold (`>= 2` rings), `Morgan Tanimoto >= 0.5` inside every pair, identical molecular formula & exact mass `< 1e-9 Da`, **unique target ring motif across ALL positions `2, 3, 4`** (no molecule contains a second ring matching the family motif at another position), **non-stereogenic exocyclic attachment root** (excludes chiral attachment atoms to prevent tetrahedral parity inversion under bond relocation), and exact RDKit single-bond relocation reproducing partner canonical isomeric SMILES verbatim.
- **Balanced zero-halogen splits (`methyl`, `methoxy`, `pyridyl` × `2-3, 2-4, 3-4`):** `2,700` anchors (`300` per `(pos, family)`) + `900` calibration pairs (`100` per cell) + `900` held-out test pairs (`100` per cell). Programmatically enforced zero overlap in `InChIKey-14` AND carbon-skeleton Murcko scaffolds across all three splits and all historical `M2D-L1..L16` panels.
- **Unified, halogen-independent, element-aware pure-physics 2D molecular graph kernel (`K_topo_general`):** `AtomPair` (`2048` bits, `0.40`) + `TopologicalTorsion` (`2048` bits, `0.20`) + anchor-standardized shortest-path histograms (`24` dims: `12` all-pair + `12` heteroatom-to-all, RBF bandwidth `48`, `0.20`) + anchor-standardized shortest-path & graph-Laplacian effective-resistance $R_{ij} = L^+_{ii} + L^+_{jj} - 2 L^+_{ij}$ moments (`16` dims: `6` global `D`, `6` global `R`, `2` degree-1 `D/R`, `2` heteroatom `D/R`, RBF bandwidth `32`, `0.20`). Built in both living mode (`broader_topo_live`, `dK/dt ≠ 0`) and end-to-end static spectral baseline (`broader_topo_static_e2e`, `dK/dt = 0`), plus the **15D RDKit global-descriptor baseline** (`broader_desc_15d`, including `BertzCT`). Calibration fits one unified ridge map per atlas entry across all `900` pooled pairs (zero family indicator at test time).
- **Chemically accurate, site-neutral evaluation sets (`s1..s8` + `example` + `familiar`):** Describe the relative positions of two functional sites / ring atoms on a six-membered aromatic ring so every sentence is chemically valid for `methyl`, `methoxy`, AND `pyridyl` (where one functional site is the ring nitrogen rather than a substituted ring carbon). Paired with the 83-entry halogen-free generic atlas (neutral prefix `"A substituted six-membered aromatic ring carries two functional sites.\nRelative ring geometry:"`, `pb_len = 16`, 8 generic clauses verified for zero forbidden spatial/halogen/benzene words, zero 2-gram and zero 3-gram overlap with `s1..s8` & `example`, and zero BPE drift on both tokenizers).

### 2.5 Wording-Blind Closed-Loop Free Generation (`FREE_GEN`)
- **Stratified held-out cohorts:** First `20` pairs per each of the `9` strata = `180` pairs (`360` molecules = exact `6 × 60` batches) from `L16_FRESH` (gates `F1`/`F2`) and `180` pairs (`360` molecules = `6 × 60`) from `L18_BROADER` (exploratory diagnostic).
- **Primary prompt (`gen_lead_hal`, arms: `unpatched`, `oracle_3`, `topo_live`, `topo_live_swap`, `topo_live_shuf_0`, `desc_15d`):** `"A disubstituted benzene ring carries a halogen atom and one other substituent.\nRelative ring geometry: In this molecule, the two groups"`.
- **Exploratory prompts:** `gen_bare_hal` (`unpatched`, `oracle_3`, `topo_live`, `topo_live_swap`) and `gen_lead_broader` (`"...Relative ring geometry: In this molecule, the two sites"`; `unpatched`, `oracle_3`, `topo_live`, `topo_live_swap`, `topo_live_shuf_0`).
- **Closed-loop decoding:** Greedy `do_sample = False`, `MAX_NEW_TOKENS = 20`, exact full-sequence forward recomputation at every step (`layers 0..p_cut-1` completely unmodified -> per-molecule per-token `w(b, t)` and `gamma(b, t)` over `t >= colon` -> inject `norm_frame_transport` (`alpha = 0.75`) at `p_cut`).
- **Hardened negation-safe deterministic parser (`parse_spatial_label`):** Truncates at first newline or non-decimal period; **conservatively abstains (`"none"`) on any explicit negation or contrastive phrase** (`not`, `non-adjacent`, `never`, `neither`, `nor`, `without`, `instead of`, `rather than`); constrains `"alternating"` to relational ring-site contexts (never `"alternating double bonds"`); distinguishes `"one/two/three carbon-carbon bond(s)"` from intervening carbon atoms; handles `"180°"` without word-boundary truncation; returns unique `{ortho, meta, para}`, `"none"`, or `"conflict"`.

---

## 3. Preflight Parity & Provenance

1. **Layer parity (`check_parity_for_layer`):** Verified before scoring on `cut21` (`Qwen`) and `cut24` (`OLMo-2`) for both halogen and broader prefixes (`add_single`, `add_stream`, `add_field`): all zero-error checks exact `0.0`, all active checks `> 0.0`.
2. **Closed-loop free-generation parity (`check_parity_for_free_gen`, 6 tokens, `b_test = 6`):** `ref_batch_mismatch == 0`, `zero_alpha_token_mismatches == 0`, `step0_zero_h_err == 0.0`, `step0_zero_logit_err == 0.0`, `pre_colon_err == 0.0`, `zero_tile_mismatch == 0`, `active_tile_mismatch == 0`, `cpu_vs_gpu_w_max_diff <= 1e-5`, `cpu_vs_gpu_gamma_max_diff <= 1e-5`, `active_logit_shift > 0.0`.
3. **Realized norm-matching assertion:** Verified at runtime that `const_post_only` matches `dyn_post_only` per-molecule, per-token L2 norms within `<= 1e-5`.
4. **Scoring window note:** For all wording-blind arms (`patch_pos = colon` or `colon+1`), `score_start_tail == score_start_full == pb_len`, so `tail_mean_lp` and `full_mean_lp` are identical by construction; the distinct secondary scoring metric is `full_sum_lp`.

---

## 4. Preregistered Decision Gates (8 Gates — Exact 1-to-1 Match with `analyze.py`)

All 95% CIs use whole-pair stratified bootstrap (`N_BOOT = 9999`, 9 strata, `alpha = 0.05`) with deterministic seed offsets: `SEED = 20261222` (`l16_fresh` scoring), `SEED + 1` (`broader` scoring), `SEED + 10` (`l16_fresh` free-gen), `SEED + 11` (`broader` free-gen). Scoring gates evaluate `prior_cal` (`score - unpatched`) on `full_mean_lp` pooled across `a1..b4` (`l16_fresh`) or `s1..s8` (`broader`).

| Gate | Model / Track / Arm | Required Checks (ALL must hold for PASS) |
|---|---|---|
| **`N1`** | `Qwen2.5-7B cut21` · reused `L16_FRESH` · `dyn_with_colon` ($\alpha = 0.75$) | 13 checks: `ind_ci[0] > 0.56`, `ass_ci[0] > 0.60`, all 3 contrasts `ind > 0.50`, `same_choice < 0.75`, `label_swap_ind < 0.45`, `label_swap_ass < 0.45`, `(live - label_swap)_ci[0] > 0.10`, `live > max_shuf` (ind & ass), `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0`, `(live - colon_single)_ci[0] > 0.04`, breadth `>= 5/8` sets (`ind > 0.55` AND `label_swap_ind < 0.45`) |
| **`N2`** | `OLMo-2-7B cut24` · reused `L16_FRESH` · `dyn_with_colon` ($\alpha = 0.75$) | Identical 13 checks on `OLMo-2-7B cut24` |
| **`R1`** | `Qwen2.5-7B cut21` · reused `L16_FRESH` · Exact norm- & coverage-matched routing `dyn_post_only` vs `const_post_only` (`t >= colon+1`) | 4 checks: `dyn_post_only_ind_ci[0] > 0.56`, `dyn_post_only_label_swap_ind < 0.45`, `(dyn_post_only - const_post_only)_ind_ci[0] > 0.0`, `(dyn_post_only - const_post_only)_ass_ci[0] > 0.0` |
| **`R2`** | `OLMo-2-7B cut24` · reused `L16_FRESH` · Exact norm- & coverage-matched routing `dyn_post_only` vs `const_post_only` (`t >= colon+1`) | Identical 4 checks on `OLMo-2-7B cut24` |
| **`B1`** | `Qwen2.5-7B cut21` · brand-new `L18_BROADER` (`methyl`, `methoxy`, `pyridyl`; sets `s1..s8`) · `dyn_with_colon` ($\alpha = 0.75$) | Identical 13 wording-blind checks PLUS check 14: **all 3 zero-halogen families (`methyl`, `methoxy`, `pyridyl`) individually `ind > 0.54`** (`14` checks) |
| **`B2`** | `OLMo-2-7B cut24` · brand-new `L18_BROADER` (`methyl`, `methoxy`, `pyridyl`; sets `s1..s8`) · `dyn_with_colon` ($\alpha = 0.75$) | Identical 14 checks on `OLMo-2-7B cut24` |
| **`F1`** | `Qwen2.5-7B cut21` · `L16_FRESH` `180`-pair subset · `gen_lead_hal` (`dyn_with_colon` $\alpha = 0.75$, greedy `20` tok) | 8 checks: `live_pair_disc_ci[0] > 0.55`, `label_swap_pair_disc < 0.45`, `(live - label_swap)_pair_disc_ci[0] > 0.10`, `(live - shuf_0)_pair_disc_ci[0] > 0.0`, `(live - desc_15d)_pair_disc_ci[0] > 0.0`, `(live - unpatched)_pair_disc_ci[0] > 0.0`, `live_exact3 > label_swap_exact3`, AND label-blind `live_exact3 > partner_wrong_exact3` |
| **`F2`** | `OLMo-2-7B cut24` · `L16_FRESH` `180`-pair subset · `gen_lead_hal` (`dyn_with_colon` $\alpha = 0.75$, greedy `20` tok) | Identical 8 checks on `OLMo-2-7B cut24` |

**Explicit non-gating diagnostics:** Pure colon-coverage toggle (`colon_plus_dyn_post − dyn_post_only`), atlas `m = 0` pooling effect (`dyn_with_colon − colon_plus_dyn_post`), with-colon routing (`dyn_with_colon − const_with_colon`), pure norm restoration at fixed `alpha = 0.5` (`dyn_with_colon_a0.5 − raw_ft_a0.5`), `L18_BROADER` norm-matched routing & living-vs-static (`broader_topo_live − broader_topo_static_e2e`), `gen_bare_hal` & `gen_lead_broader` free generation, full verbatim generated strings, full-dataset norm/gamma logs, and `full_sum_lp`.
