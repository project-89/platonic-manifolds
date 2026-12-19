# M2D-L16 — Fresh Unseen Isomer Panel & Cross-Family (`OLMo-2-7B`) Causal Steering Generalization

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Parent chain:** `M2D-L8` -> `M2D-L9` -> `M2D-L11` -> `M2D-L13` -> `M2D-L14` -> `M2D-L15` -> **`M2D-L16`**  
**Frozen recipients (two completely independent first-party Apache-2.0 base model families):**
1. **`Qwen/Qwen2.5-7B`** (`Qwen2ForCausalLM`, BF16, `sdpa`, 28 layers, `d = 3584`, exact pinned revision `d149729398750b98c0af14eb82c78cfe92750796`, primary 75%-depth layer **`cut21`** = `21/28`).
2. **`allenai/OLMo-2-1124-7B`** (`Olmo2ForCausalLM`, post-norm + QK-norm, 4T-token `OLMo-mix-1124` + `Dolmino-mix-1124` open training mix, cl100k BPE tokenizer, BF16, `sdpa`, 32 layers, `d = 4096`, exact pinned revision `7df9a82518afdecae4e8c026b27adccc8c1f0032`, primary 75%-depth layer **`cut24`** = `24/32` matching `21/28 = 0.75` strictly by fractional depth; secondary diagnostic layer **`cut20`** = `20/32 = 62.5%`).

**Molecular inputs & strict disjointness:**
- **Frozen `L8` manifold & calibration (zero refitting):** Reuses bit-identical `L8` 4,095-anchor topological manifold (`ref_topo_live`, `l8p_topo_live`, `l8p_topo_fixed`, `ref_desc`, `l8p_desc`, `l8p_group`) from sealed `M2D-L13`/`L14`/`L15` (`SHA-256 = 5e4ccf33911aaa50d9981461a0cabe2fc83e11bd5b7471a58ae5ad9584750365`).
- **Brand-new unseen evaluation panel (`L16_FRESH`):** **900 fresh disubstituted-benzene pairs** (`1,800` molecules, `100` per `{2-3, 2-4, 3-4} × {Br, Cl, F}` cell) selected deterministically by SHA-256 hash order from **22 never-previously-scanned PubChem shards** (`shard_020.parquet`–`shard_041.parquet` at pinned dataset revision `d4240af10be3a99139ae33e240afcd1807dcb52d`, see `sources.json`), excluding **100% of all historical connectivity keys and Bemis–Murcko scaffolds across `M2D-L1..L9`** (including all 4,095 `L8` anchors, 960 `L8` calibration pairs, 900 `L9` pairs, and `L1..L7` cohorts). Every pair passes `verify_pairs` (exact one-halogen move, zero formula/mass error `< 1e-9 Da`, multiring scaffold uniqueness). Fresh molecules are embedded inductively onto the frozen `L8` anchors via `insert_queries_inductive` (zero anchor drift `0.0`; mandatory self-check verifies `L9` recomputation matches sealed `q_topo_live`, `q_topo_fixed`, and `q_desc` within `<= 1e-4`).
- **Locked `L9` bridge panel:** The 900 locked `L9` pairs are also evaluated on `OLMo-2-1124-7B` (`cut24`) for direct apple-to-apple cross-family comparison against `M2D-L15` `Qwen2.5-7B`.

**Regularization & Statistics:** `LAM_DIFF = 0.05` (exact historical continuity), `SEED = 20261220`, `N_BOOT = 9999`, exact matched `batch_size = 60` across all unpatched baselines, tiled 3-row oracles, and 1,800-molecule arms (`max_tile_copy_spread <= 1e-6`).

---

## 1. Scientific Questions

`M2D-L15` established in `Qwen/Qwen2.5-7B` on the locked `L9` panel that single-token causal steering attenuates sharply after one intervening shared token (`79.11% -> 51.37%` at `K=1`), fails cross-position transfer (`cal K=10` at `K=0`: `51.17%`), and rescues the full-sentence `M2D-L9` benchmark (`70.94% / 81.19%`, `6/8` sets) once `patch_pos` is placed and recalibrated at each set's shared opening stem. Two major boundaries remained open:

1. **Fresh unseen molecular panel (`L16_FRESH`):** Do immediate-branch (`Block 1`) and set-level branch-aligned full-sentence (`Block 3`, `a1..b4`) causal steering generalize with zero refitting to 900 brand-new, scaffold-disjoint, never-before-seen isomer pairs in `Qwen2.5-7B`?
2. **Independent second model family (`allenai/OLMo-2-1124-7B`):** In an architecturally and tokenizer-distinct open-weights family (`Olmo2ForCausalLM` post-norm + QK-norm, cl100k BPE, `OLMo-mix-1124` + `Dolmino-mix-1124`, without claiming proven zero-overlap web-corpus independence): (a) do immediate-branch steering (`Block 1 K=0`, `G3`) and position-matched endpoint attenuation across `K ∈ {0, 1, 3, 6, 10}` (`G4`, accompanied by the fixed-`K=0` sweep and complete `2 × 2` endpoint factorial to separate distance attenuation from cross-position transfer) replicate on the brand-new **`L16_FRESH`** panel, and (b) does set-level branch-aligned full-sentence steering on `a1..b4` replicate on **both** `L16_FRESH` (`G5`, double generalization) and the locked `L9` panel (`G6`, cross-family apple-to-apple bridge)?
3. **Direct geometric measurement of inter-plane angles (resolving `M2D-L15` Astra P1-1):** For both `Qwen2.5-7B` and `OLMo-2-1124-7B`, we explicitly compute and archive the exact 2D subspace principal angles $(\theta_1, \theta_2) = \arccos(\sigma_i(B_0^\top B_{10}))$ in degrees and centered 3-site cosine alignments between `K = 0` and `K = 10` (and between every Block 3 stem basis and the `":"` basis), directly testing whether the calibration plane rotates across syntactic token roles.

---

## 2. Exact Prompts, Tokenization, & Arm Schedules

Prompts and continuations are **bit-for-bit identical** to `M2D-L15` (verified at runtime for zero BPE drift on BOTH `Qwen2.5-7B` and `OLMo-2-1124-7B`, which yield identical `pb_len = 23`, exact 10-token Block 1 stem `U_10 = " in this aromatic ring, the two groups sit on"`, token-0 branching across all 4 Block 1 sets `d_prim, d_alt, d_num, d_fam`, and exact Block 3 stems `K = [4, 7, 8, 4, 9, 11, 3, 0, 3, 7]` across `a1..b4, example, familiar`). All unfamiliar continuations are strictly checked for zero matches to `r"\b(ortho|meta|para|1,2|1,3|1,4)\b"`.

### Schedule A — `Qwen/Qwen2.5-7B` at `cut21` (`L16_FRESH` panel only; `L9` already archived in `M2D-L15`)
- **Batch-60 matched unpatched + text-only exact oracles:** Block 1 (`K ∈ {0, 1, 3, 6, 10}` `single`, `K ∈ {0, 10}` `stream_a1.0`, `cross_k10_at_k0`, `cross_k0_at_k10`), Block 2 (`single`, `stream_a1.0`), Block 3 (`branch_single`).
- **Block 1 (`L16_FRESH`, 12 conts):**
  - `K = 0`: `k0__topo_live__single`, `_swap`, `_shuf_0..3`, `k0__topo_static_full__single`, `k0__desc_15d__single`, `k0__topo_live__stream_a1.0`, `_swap`.
  - `K = 1`: `k1__topo_live__single`, `fixed_k0_at_k1__topo_live__single`.
  - `K = 10` & `2 × 2` endpoints: `k10__topo_live__single`, `_swap`, `k10__topo_live__stream_a1.0`, `_swap`, `cross_k10_at_k0__topo_live__single`, `_swap`, `cross_k0_at_k10__topo_live__single`, `_swap`.
- **Block 2 (`L16_FRESH`, 30 conts):** `topo_live__single` (exact matched `full_mean_lp` colon baseline for `G2`).
- **Block 3 (`L16_FRESH`, 30 conts):** `topo_live__branch_single`, `_swap`, `_shuf_0..3`, `topo_static_full__branch_single`, `desc_15d__branch_single`.

### Schedule B — `allenai/OLMo-2-1124-7B` at primary `cut24` (75% depth) & secondary `cut20` (62.5% depth)
- **`cut24` Batch-60 matched unpatched + text-only exact oracles:** Block 1 (all 5 `K ∈ {0, 1, 3, 6, 10}` `single` + `stream_a1.0`, `fixed_k0_at_k{1,3,6}`, `cross_k10_at_k0`, `cross_k0_at_k10`), Block 2 (`single`, `stream_a0.5`, `stream_a1.0`), Block 3 (`branch_single`).
- **`cut24` Block 1 (`L16_FRESH`, 12 conts):**
  - `K = 0`: `k0__topo_live__single`, `_swap`, `_shuf_0..3`, `k0__topo_static_full__single`, `k0__desc_15d__single`, `k0__topo_live__stream_a1.0`, `_swap`.
  - `K ∈ {1, 3, 6}`: `k{K}__topo_live__single`, `fixed_k0_at_k{K}__topo_live__single`.
  - `K = 10` & complete `2 × 2` factorial: `k10__topo_live__single`, `_swap`, `k10__topo_live__stream_a1.0`, `_swap`, `_shuf_0..3`, `k10__desc_15d__stream_a1.0`, `cross_k10_at_k0__topo_live__single`, `_swap`, `cross_k0_at_k10__topo_live__single`, `_swap`.
- **`cut24` Block 2 (`L16_FRESH`, 30 conts):** `topo_live__single`, `topo_live__stream_a1.0`, `_swap`.
- **`cut24` Block 3 (`L16_FRESH`, 30 conts):** `topo_live__branch_single`, `_swap`, `_shuf_0..3`, `topo_static_full__branch_single`, `desc_15d__branch_single`.
- **`cut24` Locked `L9` Cross-Family Bridge (30 conts):**
  - Block 2 (`L9`): `topo_live__single`.
  - Block 3 (`L9`): `topo_live__branch_single`, `_swap`, `_shuf_0..3`, `topo_static_full__branch_single`, `desc_15d__branch_single`.
- **`cut20` Secondary Depth Diagnostic (`OLMo-2-1124-7B`, `L16_FRESH`, non-gating):**
  - Batch-60 oracles (`Block 1 K=0`, `Block 3 branch_single`) + Block 3 (`L16_FRESH`): `topo_live__branch_single`, `_swap`, `_shuf_0..1`, `desc_15d__branch_single`.

---

## 3. Preflight Parity, Provenance, & Geometric Diagnostics

1. **Exact `0.0` GPU parity (`check_parity_for_layer`):** Verified BEFORE scoring any molecule on `qwen/cut21`, `olmo2/cut24`, and `olmo2/cut20` for all 9 zero-checks (`noop_single`, `noop_stream`, `tail_vs_full_noop`, `tail_vs_full_single_probe`, `tail_vs_full_stream_probe`, `prefix`, `before_single`, `before_stream`, `head`) and 3 active checks (`single_change`, `stream_change`, `stream_minus_single_post > 0`).
2. **Batch-shape matching:** All unpatched (`1 × 60`), oracle (`3 × 20 = 60`), and molecular (`1,800 = 30 × 60`) runs execute at exact `batch_size = 60` (`max_tile_copy_spread <= 1e-6`).
3. **Exact inter-plane principal angles:** For every `(model, layer)`, `run_gpu.py` computes and saves `principal_angles_deg(B_a, B_b)` (`arccos(clip(svdvals(B_a.T @ B_b), 0, 1)) * 180 / pi`) and centered 3-site cosine alignments between `K=0` and each `K ∈ {1, 3, 6, 10}`, plus between each Block 3 set's stem basis and the `":"` basis.
4. **Calibration shuffles:** Independent Rademacher `±1` calibration-pair sign flips across the 960 `L8` calibration pairs (deterministic per-tag RNG from `SEED = 20261220`).
5. **Descriptive static control:** `topo_static_full` shares frozen `L8` anchors with `topo_live`, while calibration-partner and evaluation-query rows differ under query insertion; interpreted descriptively rather than as an isolated evaluation-time plasticity test.

---

## 4. Preregistered Decision Gates (6 Gates — Exact 1-to-1 Match with `analyze.py`)

All CIs use stratified whole-pair bootstrap (`N_BOOT = 9999`, `SEED = 20261220`, stratified by 9 halogen × contrast cells, 95% CI `alpha = 0.05`) on `prior_cal` (`score - unpatched`).

| Gate | Target Model / Panel / Arm | Required Checks (ALL must hold for PASS) |
|---|---|---|
| **G1** | `Qwen2.5-7B cut21` · **`L16_FRESH`** · B1 `K=0` `topo_live__single` (pooled `d_prim, d_alt, d_num`, `tail_mean_lp`) | `ind_ci[0] > 0.60`, `ass_ci[0] > 0.65`, all 3 contrasts `ind > 0.50`, `same_choice < 0.70`, `swap_ind < 0.45`, `swap_ass < 0.45`, `(live - swap)_ci[0] > 0.15`, `live_ind > max_shuf_ind`, `live_ass > max_shuf_ass`, `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0` |
| **G2** | `Qwen2.5-7B cut21` · **`L16_FRESH`** · B3 `a1..b4` `topo_live__branch_single` (`tail_mean_lp` + matched `full_mean_lp` gain vs B2) | On `tail_mean_lp`: `ind_ci[0] > 0.58`, `ass_ci[0] > 0.63`, all 3 contrasts `ind > 0.50`, `same_choice < 0.75`, `swap_ind < 0.45`, `swap_ass < 0.45`, `(live - swap)_ci[0] > 0.12`, `live_ind > max_shuf_ind`, `live_ass > max_shuf_ass`, `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0`, breadth `>= 6/8` sets in `a1..b4` with `ind > 0.55` AND `swap_ind < 0.45`. **On matched `full_mean_lp`:** `(branch_full - colon_single_full)_ci[0] > 0.05` |
| **G3** | `OLMo-2-7B cut24` · **`L16_FRESH`** · B1 `K=0` `topo_live__single` (pooled `d_prim, d_alt, d_num`, `tail_mean_lp`) | `ind_ci[0] > 0.58`, `ass_ci[0] > 0.63`, all 3 contrasts `ind > 0.50`, `same_choice < 0.75`, `swap_ind < 0.45`, `swap_ass < 0.45`, `(live - swap)_ci[0] > 0.12`, `live_ind > max_shuf_ind`, `live_ass > max_shuf_ass`, `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0` |
| **G4** | `OLMo-2-7B cut24` · **`L16_FRESH`** · B1 position-matched `single_tok` endpoint attenuation (`K ∈ {0, 1, 3, 6, 10}`) | `Gate G3` PASS, `(ind(K=0) - ind(K=10))_ci[0] > 0.05`, `(ass(K=0) - ass(K=10))_ci[0] > 0.05`, Spearman `rho(K, ind) < 0` across `K ∈ {0, 1, 3, 6, 10}` *(establishes endpoint attenuation and negative rank trend; fixed-`K=0` sweep and `2 × 2` factorial provide diagnostic separation of one-token drop vs. cross-position transfer)* |
| **G5** | `OLMo-2-7B cut24` · **`L16_FRESH`** · B3 `a1..b4` `topo_live__branch_single` (`tail_mean_lp` + matched `full_mean_lp` gain vs B2) | On `tail_mean_lp`: `ind_ci[0] > 0.56`, `ass_ci[0] > 0.61`, all 3 contrasts `ind > 0.50`, `same_choice < 0.75`, `swap_ind < 0.45`, `swap_ass < 0.45`, `(live - swap)_ci[0] > 0.10`, `live_ind > max_shuf_ind`, `live_ass > max_shuf_ass`, `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0`, breadth `>= 5/8` sets in `a1..b4` with `ind > 0.55` AND `swap_ind < 0.45`. **On matched `full_mean_lp`:** `(branch_full - colon_single_full)_ci[0] > 0.04` |
| **G6** | `OLMo-2-7B cut24` · **Locked `L9`** · B3 `a1..b4` `topo_live__branch_single` (`tail_mean_lp` + matched `full_mean_lp` gain vs B2) | Identical criteria to `G5` (`ind_ci[0] > 0.56`, `ass_ci[0] > 0.61`, all 3 contrasts `> 0.50`, `same_choice < 0.75`, `swap < 0.45/0.45`, `d_swap_ci[0] > 0.10`, beat shuffles & `desc_15d`, breadth `>= 5/8`, matched `full_mean_lp` gain `ci[0] > 0.04`) |

**Explicit non-gating diagnostics:** `OLMo-2` `cut20` secondary depth check, `OLMo-2` & `Qwen` `K=10` & `Format B` `stream_a1.0` arms, `2 × 2` cross-position arms & fixed-`K=0` sweep, inter-plane principal angles $(\theta_1, \theta_2)$, `topo_static_full` descriptive parity, `d_fam`/`example`/`familiar` positive controls, and `tail_sum_lp` / `full_mean_lp` secondary readouts.
