# M2D-L14 · Zero-Mean Differential Molecular Causal Steering in Frozen Qwen2.5-7B

**Status:** Pre-registered protocol (locked prior to GPU execution) · **Evidence Tier:** `PRELIMINARY / EXPLORATORY` · **Repository:** `platonic-manifolds`

---

## 1. Scientific Question & Motivation

In `M2D-L13`, replacement steering ($\tilde{h}(x) = \mu_{f3} + r_{f3} B_{f3} \hat{u}(x)$) at `Qwen2.5-7B` `cut14` produced a strong *paired* causal steering signal on `unfamiliar_primary` (`69.67% [66.67, 72.56]`, reversing to `28.56% [25.78, 31.44]` under contrast-specific label swap), yet collapsed to `50.00%` individual accuracy (`100.0%` same-choice). Diagnostic inspection of the archived `M2D-L13` `cut14` log-probabilities revealed a `0.205`-nat empirical continuation offset (`-0.134`, `-0.211`, `-0.006` nats averaged across the molecular arm relative to unpatched `h_neutral`) — roughly $10\times$ larger than the `~0.019`-nat per-molecule spread. Removing that constant per-continuation offset post hoc lifted `M2D-L13` `cut14` `pair_diff_l8_960` individual accuracy from `50.00%` to `65.06%` (`same_choice = 51.4%`, swap `34.33%`), while `unfamiliar_alt` (`48.78%`) and `familiar_control` (`53.22%`) remained weak on that single-template Morgan `512D` run. Because `M2D-L13` did not archive an independent `mu_origin` pass, attributing that empirical offset specifically to replacing `h_neutral` with `mu_f3` remained a hypothesis until tested directly.

**M2D-L14** directly tests two strictly zero-leakage, single-molecule causal hypotheses on frozen `Qwen2.5-7B` (BF16, `sdpa`, exact batch-shape-matched causal parity `0.0`), using both our ring-ordered pure-physics 2D Topological + Effective-Resistance Coherence Capital manifold (`topo_256d_live`, `Gate B4-v2` PASS, new at `cut14`) and historical Morgan `512D` (`morgan_512d_live`, exact `M2D-L13` continuity), calibrated strictly on `L8`'s `960` within-scaffold partner pairs and evaluated on `900` strictly scaffold-disjoint unseen `L9` isomer pairs (`0` overlap):

1. **Origin-Preserving Additive Steering (`add_zero_mean`, PRIMARY):**
   Keep $h^{(L)}_{\text{neutral}}$ intact and add the centered-plane molecular displacement directly onto the untouched neutral residual stream:
   $$\tilde{h}^{(L)}_{\text{add}}(x; \alpha) = h^{(L)}_{\text{neutral}} + \alpha \cdot \Delta h^{(L)}(x), \qquad \Delta h^{(L)}(x) = r^{(L)}_{f3} \cdot B^{(L)}_{f3} \hat{u}^{(L)}(x)$$
   with native step size $\alpha = 1.0$ (zero tuned scaling knobs). Because the calibration plane is centered ($\sum_{k=0}^2 (h_{f3,k} - \mu_{f3}) = 0$) and $\tilde{h}^{(L)}_{\text{add}}(0) = h^{(L)}_{\text{neutral}}$ identically, there is no calibration-mean replacement offset (note: nonlinear unit-circle normalization $\hat{u}(x) \in S^1$ does not guarantee exact zero empirical mean over unseen `L9` queries; no test-set centering is applied). Every molecule is scored completely independently against the shape-matched unpatched neutral baseline $\text{mean\_lp}(c \mid h_{\text{neutral}})$.
2. **Calibration-Origin Replacement Ablation (`replace_vs_mu`):**
   Apply `M2D-L13`'s exact replacement patch $\tilde{h}^{(L)}_{\text{replace}}(x) = \mu^{(L)}_{f3} + r^{(L)}_{f3} B^{(L)}_{f3} \hat{u}^{(L)}(x)$, and compare scoring against `unpatched_mean_lp` (`M2D-L13` baseline) vs. scoring against a single zero-molecule, zero-query calibration-origin pass `mu_origin_mean_lp` $= \text{mean\_lp}(c \mid \mu^{(L)}_{f3})$ — directly testing whether replacing `h_neutral` with `mu_f3` caused `M2D-L13`'s constant continuation offset.

---

## 2. Locked Datasets, Splits, Model & Continuation Suites

### 2.1 Molecular Data & Disjointness (Reused Verbatim from Sealed `M2D-L13` Bundle)
* Source bundle: sealed `M2D-L13` `molecular.npz` verified by exact SHA-256 digest in `lock.json` (`4,095` `L8` references, `960` `L8` within-scaffold partner pairs, `900` fresh `L9` unseen scaffold pairs; `5,955` unique Bemis–Murcko scaffolds and `7,815` unique connectivity keys across `L8` and `L9`, verified `0` overlap).
* Molecular representations (all fitted strictly on `L8`):
  * **`topo_256d_live`** (primary): Pure-physics 2D AtomPair + halogen shortest-path + graph-Laplacian effective-resistance Coherence Capital (`256D`, `dK/dt ≠ 0` query insertion, `Gate B4-v2` PASS).
  * **`topo_256d_fixed`**: Matched static query insertion (`dK/dt = 0`; shares frozen `L8` anchors with `topo_256d_live` — preserve this distinction in reporting).
  * **`morgan_512d_live`** (co-primary historical continuity) and **`morgan_512d_fixed`** (end-to-end static baseline).
  * **`desc_15d`**: 15D ordinary physical descriptors (negative control; `allow_zero_norm=True` strictly on `desc_15d` for exact zero-difference pairs).
* Calibration map (`pair_diff_l8_960`): Exact ridge regression ($\lambda = 0.05$, matching `M2D-L13` `LAM_DIFF = 0.05` identically) fitted strictly on `L8`'s `960` within-scaffold partner differences $\Delta x_i = x_{i,a} - x_{i,b} \mapsto \Delta y_i = y_{f3,a} - y_{f3,b} \in \mathbb{R}^2$, applied to single unseen `L9` molecules centered by the `L8` 4,095-reference mean $\mu_{\text{mol}}$ and normalized to unit direction $\hat{u}(x) = \text{unit}((x - \mu_{\text{mol}}) M) \in S^1$. An unnormalized amplitude-preserving variant (`add_linear`, scaled strictly by the `L8` RMS radius of `(l8p - mu_mol) @ M`) is included as a diagnostic ablation at `cut14`. Note: contrast-specific label swaps (`*_swap`) fit three `L8`-only swapped regressions (`2<->3`, `2<->4`, `3<->4`) and route each evaluation pair by its contrast `l9_group` (exact `M2D-L11`/`M2D-L13` contrast-conditioned reversal control; distinct from label-blind single-molecule live prediction, which never inspects `l9_group`).

### 2.2 Frozen Language Model
* **`Qwen/Qwen2.5-7B`** (28 layers, `hidden_size = 3584`), pinned to the exact `M2D-L11`/`M2D-L13` commit `d149729398750b98c0af14eb82c78cfe92750796` with per-file SHA-256 verification inherited from the sealed `M2D-L13` lock, BF16, `attn_implementation="sdpa"`, `torch.inference_mode()`. (`Qwen2.5-1.5B` is intentionally excluded because even its text-only `oracle_familiar` alignment failed below chance at `43.75%` in `M2D-L13`.)

### 2.3 Two Complementary Steering Continuation Formats
All unfamiliar continuations are programmatically verified to contain **zero** occurrences of forbidden position words (`\b(ortho|meta|para|1,2|1,3|1,4)\b`, case-insensitive; word-boundary regex so `"separated"` is permitted).

1. **Format B — Broad Multi-Wording `L9` Suite (PRIMARY GENERALIZATION BENCHMARK, `30` continuations):**
   * **Neutral prefix:**
     `"A disubstituted benzene ring carries a halogen atom and one other substituent.\nRelative ring geometry:"`
   * **Matched familiar calibration prompts (`3`):**
     `"A disubstituted benzene ring carries a halogen atom and one other substituent; the halogen is at the {ortho / meta / para} position.\nRelative ring geometry:"`
   * **Continuations:** All **8 locked `M2D-L9` unfamiliar wording sets** (`a1, a2, a3, a4, b1, b2, b3, b4` = `24` independent English sentences, prefixed with `" "`), plus locked `example` (`3` sentences) and locked `familiar` (`3` sentences, positive control).
   * Eliminates single-template lexical fragility by averaging across all 8 independently authored `L9` unfamiliar wording sets never previously scored in causal steering.

2. **Format A — Exact Historical `M2D-L11`/`M2D-L13` Suite (EXACT 1-VARIABLE ABLATION, `9` continuations):**
   * **Neutral prefix:** Exact `M2D-L11`/`M2D-L13` neutral prefix (`"A disubstituted benzene ring carries a halogen atom and one other substituent.\nRelative ring geometry: the two substituents sit on"`).
   * **Calibration prompts (`3`):** Exact `M2D-L13` `oracle_familiar_prompts` (`"The halogen is present at the {ortho / meta / para} position.\nRelative ring geometry: the two substituents sit on"`).
   * **Continuations:** Exact `M2D-L11`/`M2D-L13` `unfamiliar_primary` (`3`), `unfamiliar_alt` (`3`), and `familiar_control` (`3`).

---

## 3. Injection Sites, Arms, Parity & Controls

### 3.1 Exact Causal Parity, Tokenizer & Batch-Shape Checks (Mandatory Pre-Scoring Gate)
Before **any** steering arm is scored on either format, `run_gpu.py` executes preflight checks across **both** Format B and Format A and **all** injection sites (`cut14`, `cut18`, `cut21`, and `ml_14_20` = `{14, 16, 18, 20}`):
* **Tokenizer boundary check:** Verify `tok.encode(prefix + cont, add_special_tokens=False) == tok.encode(prefix, add_special_tokens=False) + tok.encode(cont, add_special_tokens=False)` across all `39` continuations (`30` Format B + `9` Format A).
* **Equal-length causal-prefix hook parity:** `noop_add == 0.0`, `noop_replace == 0.0`, `prefix == 0.0`, `before == 0.0`, `head == 0.0`, and `zero_change > 0.0`.
* **Batch-shape baseline parity:** Default scoring uses `batch_size = 200` (exact divisor of `1,800`: `9` identical tiles, zero remainder shape). Both `unpatched` (`zero_add` tiled to `batch_size`) and `mu_origin` (`replace` tiled to `batch_size`) are scored at the **exact same `batch_size`** as every molecular arm, asserting `0.0` row spread across the tile and recording any discrepancy against `bs = 1` in `run_meta.json`.

### 3.2 Injection Sites & Arms
* **Primary cut (`cut14`, `50%` depth — full matched control suite on BOTH Format B and Format A):**
  * **Reference passes:** `unpatched` (`h_neutral`), `mu_origin` (`mu_f3`), `oracle_add_unit` (`alpha in {0.5, 1.0, 2.0, 4.0}`), `oracle_add_exact` (`alpha = 1.0`), `oracle_replace_exact` (`h_fam3`), `oracle_replace_unit` (`mu_f3 + r_f3 * unit(h_fam3 - mu_f3)`).
  * **`topo_256d` additive arms (`9`):** `topo_live__add`, `topo_static_full__add`, `topo_live__add_swap`, `topo_live__add_shuffle_0..3` (`4` independent random sign-flip shuffles of `L8`'s `960` pairs), plus diagnostic `topo_live__add_alpha2` (`alpha = 2.0`) and `topo_live__add_linear` (amplitude-preserving ridge prediction scaled strictly by `L8` calibration RMS).
  * **`morgan_512d` additive arms (`7`):** `morgan_live__add`, `morgan_static_full__add`, `morgan_live__add_swap`, `morgan_live__add_shuffle_0..3` (`4` independent shuffles).
  * **Descriptor additive negative control (`1`):** `desc_15d__add`.
  * **Matched `replace` ablation suite (`9`, evaluated under BOTH `prior_cal` and `mu_cal`):** `topo_live__replace`, `topo_live__replace_swap`, `topo_live__replace_shuffle_0..3` (`4` shuffles), `morgan_live__replace`, `morgan_live__replace_swap`, `desc_15d__replace`.
  * *(Total at `cut14`: `26` full arms per format.)*
* **Co-registered secondary depth & multi-layer ladder (`cut18`, `cut21`, `ml_14_20` = `{14, 16, 18, 20}` with per-layer additive step `0.25 * Delta_h^{(L)}`):**
  * Reference passes (`unpatched`, `mu_origin` for single-layer, `oracle_add_unit` dose-response, `oracle_add_exact`, `oracle_replace_exact`) + `8` full arms each: `topo_live__add`, `topo_static_full__add`, `morgan_live__add`, `desc_15d__add`, `topo_live__add_swap`, `morgan_live__add_swap`, `topo_live__add_shuffle_0`, `topo_live__add_shuffle_1`.

---

## 4. Pre-Registered Readouts, Statistics & Decision Gates

* **Primary single-molecule readout (`prior_cal`):** For each molecule $m$, continuation $c$, and wording triplet $w$, score $\Delta(m, c) = \text{mean\_lp}(c \mid \tilde{h}(m)) - \text{mean\_lp}(c \mid h_{\text{neutral}})$. For an isomer pair $(m_a, m_b)$ with true sites $(a, b)$, individual margins are $d_a = \Delta(m_a, c_a) - \Delta(m_a, c_b)$ and $d_b = \Delta(m_b, c_b) - \Delta(m_b, c_a)$; individual credit is $\frac{1}{2}(\text{credit}(d_a) + \text{credit}(d_b))$, paired assignment credit is $\text{credit}(d_a + d_b)$, and `same_choice` is the fraction of pairs choosing the same continuation for both isomers ($\mathbb{I}[\text{sign}(d_a) = -\text{sign}(d_b)]$, with ties split `0.5`). **Zero test-set centering is used in any gate.**
* **Calibration-origin ablation readout (`mu_cal`, strictly for `__replace` arms):** Identical formula replacing $\text{mean\_lp}(c \mid h_{\text{neutral}})$ with $\text{mean\_lp}(c \mid \mu_{f3})$.
* **Uncertainty:** `9,999` stratified whole-pair bootstrap draws (resampling whole unseen `L9` scaffolds within the `9` contrast $\times$ element strata; `seed = 20261218`). Primary `cut14` gates use two-sided `95%` CIs; the secondary 3-site depth ladder (`cut18`, `cut21`, `ml_14_20`) uses Bonferroni-adjusted `98.33%` CIs (`alpha = 0.05 / 3`).
* **Secondary diagnostic metrics (non-gating, reported transparently):** `sum_lp` scores, `familiar` control, `unfamiliar_alt`, `example`, per-wording breakdown across `a1..b4`, and `oracle` dose-response (`alpha in {0.5, 1.0, 2.0, 4.0}`).

### Pre-Registered Gates (ALL Conditions Required for PASS)

1. **`Gate S1` (PRIMARY — Format B Broad 8-Set `L9`, `cut14`, `topo_live__add`, `prior_cal`):**
   * Pooled 8-set `ind` `95%` CI lower bound `> 52.0%` AND `ass` `95%` CI lower bound `> 55.0%`;
   * Every contrast (`2-3`, `2-4`, `3-4`) strictly `> 50.0%` on pooled 8-set `ind`;
   * `same_choice < 75.0%`;
   * Label-swap reversal: `topo_live__add_swap` `ind < 48.0%`, `ass < 45.0%`, and paired `live - swap` `95%` CI lower bound `> +5.0 pp` on `ind`;
   * Controls: `live - mean(shuffle_0..3)` `95%` CI lower bound `> 0` on `ind` AND `live > max(shuffle_0..3)` on both `ind` and `ass`; AND `live - desc_15d__add` `95%` CI lower bound `> 0` on `ind`;
   * Causal mechanism improvement: `topo_live__add - topo_live__replace` (both `prior_cal`) `95%` CI lower bound `> +2.0 pp` on `ind` AND lower `same_choice`.
2. **`Gate S2` (CO-PRIMARY — Format B Broad 8-Set `L9`, `cut14`, `morgan_live__add`, `prior_cal`):**
   * Exact same six criteria applied to `morgan_live__add` against `morgan_live__add_swap`, `morgan_live__add_shuffle_0..3`, `desc_15d__add`, and `morgan_live__replace` (`prior_cal`).
3. **`Gate S3` (EXACT `M2D-L13` CONTINUITY & 1-VARIABLE ABLATION — Format A `unfamiliar_primary`, `cut14`, `topo_live__add` & `morgan_live__add`, `prior_cal`):**
   * Reported separately for `morgan_live__add` (`S3-morgan`, exact historical `M2D-L13` continuity at `λ = 0.05`) and `topo_live__add` (`S3-topo`, new topological extension at `cut14` compared against within-L14 `topo_live__replace`): `ind` `95%` CI LB `> 55.0%`, `ass` `95%` CI LB `> 60.0%`, all 3 contrasts `ind > 50.0%`, `same_choice < 75.0%`, matched `swap` `ind < 45.0%` & `ass < 40.0%` (`live - swap` CI LB `> +10.0 pp`), beats `max(shuffle_0..3)` & `mean(shuffle)` CI LB `> 0`, beats `desc_15d__add` CI LB `> 0`, AND beats matched `__replace` (`prior_cal`) with `live - replace` `95%` CI LB `> +5.0 pp` on `ind` AND strictly lower `same_choice` (`same_choice < replace_same_choice`).
4. **`Gate S4` (CALIBRATION-ORIGIN ABLATION — `topo_live__replace` under `mu_cal` at `cut14`):**
   * Reported separately for Format B (`S4-B`, all criteria of `S1` including `same_choice < replace_prior_same_choice`) and Format A `unfamiliar_primary` (`S4-A`, all criteria of `S3` including `same_choice < replace_prior_same_choice`) evaluating `topo_live__replace` under `mu_cal` against its fully matched replacement controls (`topo_live__replace_swap`, `topo_live__replace_shuffle_0..3`, `desc_15d__replace` all under `mu_cal`, and `topo_live__replace` under `prior_cal`), verifying whether subtracting ONLY the single zero-molecule `mu_origin` pass resolves the `M2D-L13` same-choice collapse. (`morgan_live__replace` and `morgan_live__replace_swap` under `mu_cal` vs. `prior_cal` are reported alongside for direct `M2D-L13` historical continuity.)
5. **`Gate S5` (SECONDARY DEPTH & MULTI-LAYER LADDER — Format B Broad 8-Set `L9` at `cut18`, `cut21`, `ml_14_20`):**
   * Evaluates `topo_live__add` at each of `cut18`, `cut21`, and `ml_14_20` with Bonferroni-adjusted **`98.33%` CIs** (`alpha = 0.05 / 3`) on criteria (1)–(5) of `S1` (using the `2` matched shuffles `topo_live__add_shuffle_0..1`, `topo_live__add_swap`, and `desc_15d__add`).

*Note on static controls:* `topo_static_full__add` (shared frozen `L8` anchors, at every injection site) and `morgan_static_full__add` (end-to-end static, at primary `cut14`) are reported alongside live arms for transparency; none of `S1–S5` requires live superiority over static controls, so a passing gate establishes causal molecular steering without claiming a specific advantage from query-time coupling plasticity.

---

## 5. Provenance & Deterministic Replay Requirements

* Clean `HEAD` commit in `platonic-manifolds` locked before bundle preparation and GPU execution.
* `run_meta.json` explicitly stamps BOTH `bundle_lock` AND `execution_commit` + `run_gpu_sha256` at runtime.
* `analyze.py` runs completely offline from archived raw `.npz` arrays and `run_meta.json` and must reproduce `summary.json` byte-for-byte on independent replay.
* All raw `.npz` files, JSON manifests, `summary.json`, and `receipts.sha256` are permanently preserved (raw `.npz` files stored locally and in external offline archive storage outside Git per repository `.gitignore`).
