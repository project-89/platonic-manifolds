# M2D-L15 — Prefix-Length & Persistent-Stream Causal Steering Ablation

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Parent chain:** `M2D-L8` -> `M2D-L9` -> `M2D-L11` -> `M2D-L13` -> `M2D-L14` -> **`M2D-L15`**  
**Frozen recipient:** `Qwen/Qwen2.5-7B` (BF16, `sdpa`, exact pinned revision `d149729398750b98c0af14eb82c78cfe92750796`, 28 layers, `d = 3584`)  
**Molecular inputs:** Bit-identical sealed `molecular.npz` from `M2D-L13`/`M2D-L14` (`SHA-256 = 5e4ccf33911aaa50d9981461a0cabe2fc83e11bd5b7471a58ae5ad9584750365`; 4,095 `L8` refs, 960 `L8` scaffold partner pairs, 900 locked `L9` evaluation pairs across `2-3`, `2-4`, `3-4`)  
**Regularization & Seed:** `LAM_DIFF = 0.05` (exact historical continuity with `M2D-L13` and `M2D-L14`), `SEED = 20261219`, `N_BOOT = 9999`, `batch_size = 60`

---

## 1. Scientific Motivation & Core Hypotheses

In `M2D-L14`, zero-mean origin-preserving additive molecular steering (`h <- h + alpha * Delta_h(x)`) passed preregistered causal steering on `Format A` at `cut14` (`61.83%` ind / `71.00%` ass, `S3-topo` PASS) and reached `87.33%` ind / `96.67%` ass in exploratory testing at `cut21` (with `100% / 100%` text-only oracle, noting that `M2D-L14`'s text-only oracles were scored at `batch_size = 3` against `batch_size = 60` baselines — a caveat eliminated in `M2D-L15` via matched `batch_size = 60` tiling), yet **failed all 6 pooled 8-set `Format B` gates** (`a1..b4`, `48.57%–51.76%` ind). Crucially, even the **text-only exact oracle** failed on `Format B` (`50.0%` at `cut21`, and `33.3%` even on familiar `ortho/meta/para` sentences), while the lone `M2D-L9` set that steered strongly in `Format B` (`b4`: `62.22% / 68.00%` at `cut21`) was also the **only** set in `a1..b4` that branches at token 0 (`K = 0` shared tokens after `":"`; every other set has `K = 3..11` shared tokens before diverging).

`M2D-L15` tests three causally sharp questions in one controlled ablation:

1. **H1 (Single-Token Prefix-Length Decay):** Holding full sentences 100% identical and sliding the position-matched single-token injection site `patch_pos(K)` backward by `K ∈ {0, 1, 3, 6, 10}` shared tokens before the branch (`P2`), does single-token steering (`h[:, patch_pos, :] += Delta_h`) decay sharply with `K` — for both molecular vectors and batch-matched text oracles? To isolate pure distance transport from position-specific recalibration, Block 1 also runs a **fixed-vector pure-distance sweep** (holding the `K = 0` calibrated vector fixed while moving only `patch_pos` across `K ∈ {0, 1, 3, 6, 10}`) and a **complete `2 × 2` endpoint factorial** (`cal K ∈ {0, 10} × inj K ∈ {0, 10}`, including both `cross_k10_at_k0__topo_live__single` and `cross_k0_at_k10__topo_live__single` plus swaps and oracles).
2. **H2 (Persistent Residual-Stream Steering — Wording-Blind Rescue):** Does adding the exact same `":"`-calibrated molecular displacement vector persistently across all post-prefix tokens (`h[:, patch_pos:, :] += alpha * Delta_h`, zero knowledge of continuation wording or branch location) rescue steering at `K = 10` (Block 1) and across the full pooled 8-set locked `M2D-L9` `Format B` benchmark (Block 2)?
3. **H3 (Set-Level Branch-Aligned Steering on Exact Locked `M2D-L9` Sentences):** Changing ZERO characters of the 8 locked `M2D-L9` full-sentence wording sets (`a1..b4`), if `patch_pos` is placed at the end of each set's exact three-way longest common opening stem (set-level `K = 0`; noting that `a2` and `b1` retain 2 extra shared tokens `" share a"` for the `2-3` contrast), does single-token origin-preserving molecular steering rescue the full 8-set `M2D-L9` benchmark?

---

## 2. Experimental Blocks & Exact Prompts

**Shared base prompt (exact `M2D-L14` Format B neutral prefix & familiar calibration prompts):**
- `P_BASE = "A disubstituted benzene ring carries a halogen atom and one other substituent.\nRelative ring geometry:"`
- `FAM_BASE[w] = "A disubstituted benzene ring carries a halogen atom and one other substituent; the halogen is at the {w} position.\nRelative ring geometry:"` for `w ∈ ("ortho", "meta", "para")`.

All unfamiliar continuations are strictly validated against `r"\b(ortho|meta|para|1,2|1,3|1,4)\b"` (case-insensitive, zero matches).

### Block 1 — Exact 1-Variable Prefix-Length Decay (`decay_curve`)
- **Shared 10-token neutral stem (`Qwen2.5-7B` verified exact 10 tokens):**
  `U_10 = " in this aromatic ring, the two groups sit on"`
- **4 continuation sets (`12` continuations; ALL 4 branch strictly at token 0 after `U_10`, zero BPE boundary drift):**
  - `d_prim` (unfamiliar, exact `M2D-L14` continuity): `" adjacent carbons on the ring."` / `" carbons separated by one ring carbon."` / `" opposite carbons across the ring."`
  - `d_alt` (unfamiliar): `" neighboring carbons that share a ring bond."` / `" alternate carbons with one carbon between them."` / `" directly opposite carbons across the ring."`
  - `d_num` (unfamiliar): `" consecutive ring corners joined by one bond."` / `" non-adjacent ring corners separated by two bonds."` / `" antipodal ring corners separated by three bonds."`
  - `d_fam` (positive control, non-gating): `" ortho ring sites."` / `" meta ring sites."` / `" para ring sites."`
- **Primary pooled evaluation:** Mean across the 3 unfamiliar sets (`d_prim`, `d_alt`, `d_num`), scoring the **exact diverging suffix** (`tail_mean_lp`, tokens strictly after `P_BASE + U_10`, identical across all `K`). Full post-colon sentence `full_mean_lp` and `sum_lp` are saved from the same forward pass as secondary diagnostics.
- **Prefix offsets:** `K ∈ {0, 1, 3, 6, 10}`, where `patch_pos(K) = len(P_BASE_ids) + (10 - K) - 1`, and calibration states `h_fam(K)` are extracted from `FAM_BASE[w] + U_10_prefix(10 - K)`.
- **Arms at primary layer `cut21` (`L = 21`):**
  - Batch-matched (`bs = 60`) unpatched baseline + batch-matched text-only exact oracles at all 5 `K` (`single`, `stream` at `alpha ∈ {0.25, 0.5, 1.0, 2.0}`, plus fixed-`K=0`-vector sweep `oracle_fixed_k0_at_k{1,3,6}`, `oracle_cross_k0_at_k10`, and `oracle_cross_k10_at_k0`).
  - `K = 0`: `k0__topo_live__single`, `k0__topo_live__single_swap`, `k0__topo_live__single_shuf_0..3`, `k0__topo_static_full__single`, `k0__morgan_live__single`, `k0__desc_15d__single`, `k0__topo_live__stream_a1.0`, `k0__topo_live__stream_a1.0_swap`.
  - `K ∈ {1, 3, 6}`: `k{K}__topo_live__single`, `k{K}__topo_live__single_swap`, `k{K}__topo_live__stream_a1.0`, `k{K}__topo_live__stream_a1.0_swap`, plus fixed-vector pure-distance arm `fixed_k0_at_k{K}__topo_live__single`.
  - `K = 10` & complete `2 × 2` endpoint factorial: `k10__topo_live__single`, `k10__topo_live__single_swap`, `k10__topo_live__single_shuf_0..1`, `k10__topo_live__stream_a1.0`, `k10__topo_live__stream_a1.0_swap`, `k10__topo_live__stream_a1.0_shuf_0..3`, `k10__topo_static_full__stream_a1.0`, `k10__desc_15d__stream_a1.0`, `k10__topo_live__stream_a0.5`, `k10__topo_live__stream_a0.5_swap`, `cross_k10_at_k0__topo_live__single`, `cross_k10_at_k0__topo_live__single_swap`, `cross_k0_at_k10__topo_live__single`, `cross_k0_at_k10__topo_live__single_swap`.
- **Historical continuity at `cut14` (`L = 14`):**
  - Batch-matched oracles at all 5 `K` (`single`, `stream` `alpha ∈ {0.25, 0.5, 1.0, 2.0}`, `oracle_cross_k10_at_k0`, `oracle_cross_k0_at_k10`).
  - Molecular arms at `K ∈ {0, 3, 10}`: `k{K}__topo_live__single` + `swap` at each `K`; plus at `K = 10` / endpoints: `k10__topo_live__stream_a1.0` + `swap`, `k10__topo_live__stream_a0.5` + `swap`, `cross_k10_at_k0__topo_live__single` + `swap`, `cross_k0_at_k10__topo_live__single` + `swap`.

### Block 2 — Exact `M2D-L14` Format B with Persistent Stream Steering (`format_b_stream`)
- **Prompts & continuations:** Exact verbatim `P_BASE`, `FAM_BASE`, and all 10 sets (`a1..b4`, `example`, `familiar`, 30 continuations) from `M2D-L14` / `M2D-L9`. `patch_pos = len(P_BASE_ids) - 1` (`":"`), zero knowledge of continuation wording or branch position.
- **Primary pooled evaluation:** Mean across the 8 locked `M2D-L9` unfamiliar sets (`a1..b4`), `mean_lp` over the full continuation after `":"` (exact `M2D-L14` Format B scoring).
- **Arms at `cut21`:**
  - Batch-matched (`bs = 60`) unpatched + oracles (`single`, `stream` at `alpha ∈ {0.25, 0.5, 1.0, 2.0}`).
  - Molecular: `topo_live__single` (exact `M2D-L14` baseline), `topo_live__stream_a1.0`, `topo_live__stream_a1.0_swap`, `topo_live__stream_a1.0_shuf_0..3`, `topo_static_full__stream_a1.0`, `morgan_live__stream_a1.0`, `desc_15d__stream_a1.0`, `topo_live__stream_a0.5`, `topo_live__stream_a0.5_swap`, `topo_live__stream_a0.5_shuf_0..1`.
- **Exploratory / secondary at `cut14`:**
  - Batch-matched oracles (`single`, `stream` at `alpha ∈ {0.25, 0.5, 1.0, 2.0}`), plus `topo_live__stream_a1.0` + `swap`, `topo_live__stream_a0.5` + `swap`.

### Block 3 — Set-Level Branch-Aligned Steering on Exact Locked `M2D-L9` Sentences (`format_b_branch`)
- **Prompts & continuations:** Exact bit-for-bit same 30 full sentences as Block 2 (`P_BASE + " " + s_c`), split at each set's exact three-way longest common token stem (`stem_s`: `K = 4, 7, 8, 4, 9, 11, 3, 0, 3, 7` for `a1..b4, example, familiar`; `b4` has `stem = ""` so it coincides with Block 2; `a2` and `b1` retain 2 extra shared tokens `" share a"` for the `2-3` contrast).
- **Injection & calibration:** For each set `s`, `patch_pos(s) = len(P_BASE_ids) + len(stem_s_ids) - 1`, and calibration states `h_fam(s)` are extracted from `FAM_BASE[w] + stem_s` (familiar-only calibration, zero held-out data).
- **Primary pooled evaluation:** Mean across `a1..b4` on post-patch diverging tail `tail_mean_lp` (`full_mean_lp` and `sum_lp` saved from the same pass as secondary checks).
- **Arms at `cut21`:**
  - Batch-matched (`bs = 60`) unpatched + oracle `oracle_branch_single`.
  - Molecular: `topo_live__branch_single`, `topo_live__branch_single_swap`, `topo_live__branch_single_shuf_0..3`, `topo_static_full__branch_single`, `morgan_live__branch_single`, `desc_15d__branch_single`.
- **Historical continuity at `cut14`:**
  - Batch-matched oracle `oracle_branch_single`, plus `topo_live__branch_single`, `topo_live__branch_single_swap`, `topo_live__branch_single_shuf_0..1`, `desc_15d__branch_single`.

---

## 3. Intervention Mechanics, Calibration, & Provenance Guarantees

1. **Molecular direction map (exact `M2D-L13`/`M2D-L14` `pair_diff_l8_960`):**
   Ridge regression (`LAM_DIFF = 0.05`) on the 960 within-scaffold `L8` partner differences `x_a - x_b -> y_f3[a] - y_f3[b]`, where `(y_f3, mu_f3, basis_f3, rad)` is the exact rank-2 PCA plane of the 3 familiar calibration states at the active `(layer, prefix)`. Query displacement `Delta_h(x) = alpha * rad * (unit((x - mu_ref) @ M) @ basis_f3.T)` (`unit_or_zero` strictly for `desc_15d`).
2. **Intervention operators:**
   - `add_single`: `h[:, patch_pos, :] <- (h[:, patch_pos, :].float() + Delta_h.float()).to(h.dtype)`
   - `add_stream`: `h[:, patch_pos:, :] <- (h[:, patch_pos:, :].float() + Delta_h[:, None, :].float()).to(h.dtype)`
   - **Zero-mean origin preservation:** Every arm adds `Delta_h` onto the unperturbed neutral hidden state (no state replacement).
3. **Null controls:**
   - **Swap (`_swap`):** Exchanges the active pair's two site labels in `L8` calibration (`site_perm`) per contrast (`2-3`, `2-4`, `3-4`).
   - **Calibration-pair sign-flip shuffles (`_shuf_k`):** Independent Rademacher `±1` sign flips across the 960 `L8` calibration pairs (fixed deterministic RNG seeded from `SEED`).
   - **Static molecular control (`topo_static_full`):** Shares frozen `L8` anchors with `topo_live` and differs only at query insertion; interpreted strictly as a topological reference rather than a live-vs-static CLR superiority test.
   - **Composition control (`desc_15d`):** 15 molecular descriptors standardized on `L8` refs.
4. **Batch-shape-matched scoring (`batch_size = 60`):**
   All unpatched baselines (`1 × 60` tiled), all text-only exact oracles (`3 × 20 = 60` tiled), and all molecular arms (`1800 = 30 × 60`) run through identical `batch_size = 60` cuBLAS/SDPA kernels. Every tiled baseline/oracle asserts `max_copy_spread <= 1e-6` (expected exact `0.0`).
5. **GPU preflight parity (`0.0` exact):**
   Before scoring any molecule, `check_parity_for_layer` verifies exact `0.0` max abs error on `noop_single`, `noop_stream`, `tail_vs_full_noop`, `tail_vs_full_single_probe`, `tail_vs_full_stream_probe`, `prefix`, `before_single`, `before_stream`, and `head`, plus strictly positive `single_change`, `stream_change`, and `stream_minus_single_post` at both `cut21` and `cut14`.

---

## 4. Preregistered Decision Gates (6 Gates — Exact 1-to-1 Match with `analyze.py`)

All CIs use stratified whole-pair bootstrap (`N_BOOT = 9999`, `SEED = 20261219`, stratified by `l9_cell`), evaluated on `prior_cal` (`score - unpatched`). All gates use `alpha = 0.05` (95% CI) except `Gate P6`, which uses Bonferroni-adjusted `alpha = 0.025` (97.5% CI) across its two co-primary `cut14` sub-checks (`P6a`, `P6b`).

| Gate | Target Arm | Required Checks (ALL must hold for PASS) |
|---|---|---|
| **P1** | Block 1 `cut21` `K = 0` `topo_live__single` (pooled `d_prim, d_alt, d_num`, `tail_mean_lp`) | `ind_ci[0] > 0.60`, `ass_ci[0] > 0.65`, all 3 contrasts `ind > 0.50`, `same_choice < 0.70`, `swap_ind < 0.45`, `swap_ass < 0.45`, `(live - swap)_ci[0] > 0.15`, `live_ind > max_shuf_ind`, `live_ass > max_shuf_ass`, `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0` |
| **P2** | Block 1 `cut21` position-matched `single_tok` decay (`K = 0` vs `K = 10` & 5-point `K ∈ {0,1,3,6,10}`) | `Gate P1` PASS, `(ind(K=0) - ind(K=10))_ci[0] > 0.05`, `(ass(K=0) - ass(K=10))_ci[0] > 0.05`, Spearman `rho(K, ind) < 0` across `K ∈ {0, 1, 3, 6, 10}` |
| **P3** | Block 1 `cut21` `K = 10` `k10__topo_live__stream_a1.0` (pooled `d_prim, d_alt, d_num`) | `ind_ci[0] > 0.55`, `ass_ci[0] > 0.60`, all 3 contrasts `ind > 0.50`, `same_choice < 0.75`, `swap_ind < 0.45`, `swap_ass < 0.45`, `(live - swap)_ci[0] > 0.10`, `live_ind > max_shuf_ind`, `live_ass > max_shuf_ass`, `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0`, `(stream - K10_single)_ci[0] > 0.03` |
| **P4** | Block 2 `cut21` `topo_live__stream_a1.0` (exact `Format B`, pooled `a1..b4`, `full_mean_lp`) | `ind_ci[0] > 0.55`, `ass_ci[0] > 0.60`, all 3 contrasts `ind > 0.50`, `same_choice < 0.75`, `swap_ind < 0.45`, `swap_ass < 0.45`, `(live - swap)_ci[0] > 0.10`, `live_ind > max_shuf_ind`, `live_ass > max_shuf_ass`, `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0`, `(stream - colon_single)_ci[0] > 0.03` |
| **P5** | Block 3 `cut21` `topo_live__branch_single` (set-level branch-aligned `a1..b4`, `tail_mean_lp` absolute + matched `full_mean_lp` gain vs Block 2) | On `tail_mean_lp`: `ind_ci[0] > 0.58`, `ass_ci[0] > 0.63`, all 3 contrasts `ind > 0.50`, `same_choice < 0.75`, `swap_ind < 0.45`, `swap_ass < 0.45`, `(live - swap)_ci[0] > 0.12`, `live_ind > max_shuf_ind`, `live_ass > max_shuf_ass`, `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0`, breadth `>= 6 / 8` sets in `a1..b4` with `ind > 0.55` AND `swap_ind < 0.45`. **On matched `full_mean_lp` window for both arms:** `(branch_full - Block2_colon_single_full)_ci[0] > 0.05` |
| **P6** | Historical `cut14` continuity (`alpha = 0.025`, 97.5% CI; BOTH `P6a` and `P6b` must hold) | **`P6a` (Block 1 `cut14`):** `ind(K=0)_ci[0] > 0.55`, `swap_ind(K=0) < 0.45`, `(ind(K=0) - ind(K=10))_ci[0] > 0.03`. **`P6b` (Block 3 `cut14` pooled `a1..b4`):** `ind_ci[0] > 0.54`, `ass_ci[0] > 0.58`, all 3 contrasts `ind > 0.50`, `same_choice < 0.75`, `swap_ind < 0.46`, `swap_ass < 0.46`, `(live - swap)_ci[0] > 0.08`, `live_ind > max_shuf_ind`, `live_ass > max_shuf_ass`, `(live - mean_shuf)_ci[0] > 0`, `(live - desc)_ci[0] > 0` |

**Explicit non-gating diagnostics (reported transparently without inflating claims):** `alpha = 0.5` persistent-stream dose arms, fixed-`K=0`-vector pure-distance sweep (`fixed_k0_at_k{1,3,6}`) and complete `2 × 2` endpoint factorial (`cross_k10_at_k0__topo_live__single`, `cross_k0_at_k10__topo_live__single` + swaps + oracles), `topo_static_full` and `morgan_live` comparisons, `d_fam` / `example` / `familiar` positive controls, `Block 2 cut14` `stream_all`, and `full_mean_lp` / `tail_sum_lp` secondary scoring checks.

**Evaluation panel note:** Like `M2D-L11`/`L13`/`L14`, this ablation evaluates on the locked 900-pair disubstituted-benzene (`L9`) panel; passing gates are reported strictly as passing preregistered causal steering ablation gates rather than fresh unseen-panel generalization.
