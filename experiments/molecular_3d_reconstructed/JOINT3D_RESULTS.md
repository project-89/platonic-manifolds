# M3D-27 (`joint3d01`) — Confirmatory Results & Honest Negative Custody

- **Study ID:** `M3D-27 / joint3d01`
- **Epistemic Tier:** `MEASURED (Audited)` upon completion of Commit-3 independent post-run audit & `--verify` (`PROVEN (Lean 4)` strictly for the 11 mathematical theorems in [`lean/Joint3DClosure.lean`](lean/Joint3DClosure.lean) under stated premises)
- **Locked Pre-Run Commits:**
  - Commit-1a (engine & molecule-blind screen): `89946fc5839aefca93ba4e948bbe6134c3f51417`
  - Commit-1b (molecule-blind screen receipt): `9969d007b8e0e25c76777ad8bf13bcd93f69d1a5`
  - Commit-2a (initial lock, R1 audited): `da3e19adbeb79d185cc999fbe65e563c25c70519`
  - Commit-2b (Astra R2 `APPROVE FOR GPU RUN` execution lock): `dcb21a701a40916532e4d7e090841ec81140b841`
- **Execution Hardware & Preflight Disclosure:** Apple Silicon MPS (`arm64`, BF16, unified `BATCH_SIZE = 60` with exact causal prefix-KV caching across Commit-1a and Commit-2; total Commit-2 runtime `14,549.8s`, `row_reversal_max_err = 0.00e+00` on both recipients). As disclosed in Commit-2b, `joint3d_screen_receipt.json` recorded `zero_parity_passed = false` on `OLMo-2` solely for the cross-width `B = 60` vs uncached `B = 1` check (`full_b1_tail_lp_diff = 0.0074467659 > 1e-3`), while matched-width `B = 60` zero-dose self-parity was `0.00e+00` and 2D KV-cache parity was `0/6` mismatches on both models; production scoring subtracts matched `B = 60` baselines.
- **Deterministic Analysis Replay:** `python -B -m experiments.molecular_3d_reconstructed.joint3d_analyze --verify` → `[VERIFY PASS]` (bit-identical `summary.json`, SHA-256 `8fb725a489e82af88973ed1987b7f6f370fcfa12838c85d5e9d79882c8988888`).
- **Standing Philosophy:** Zero neural networks, zero backpropagation, zero LLM weight training in all physical substrates. Calibration labels supply an external supervisory drive for closed-form ridge readouts and living coupling updates (`dK/dt != 0`).

---

## 1. Executive Holm-4 Confirmatory Verdict Table ($\alpha_{\mathrm{FWER}} = 0.05$)

| Gate | Confirmatory Hypothesis | Raw IUT $p$ | Holm-4 Adj. $p$ | Verdict | Primary Outcome Summary |
|---|---|---:|---:|---|---|
| **J1** | Dual-7B real 2D+3D joint compositional steering & real-molecule $3\times 3$ surgical selectivity (`96` unseen 3D ring pairs = `192` mols) | `1.000000` | `1.000000` | **`FAIL`** | **Honest dual-recipient fail** (`Qwen` failed molecule-blind `synth >= 85%` at `38.54%`, real `joint8 = 46.09%`, severe `pol -> ring3d` cross-talk `M_02 = 0.6198`). **Exploratory single-recipient contrast (`OLMo-2`):** `synth = 100.00%`, real `fam_a joint8 = 81.51%`, `both_correct = 77.60%`, `chem = 100.00%`, `ring3d = 100.00%`, `pol = 81.51%` (`p_pol = 0.313759` vs `> 75%`), `fam_b joint8 = 82.81%`, `fam_a` surgical $M_{ii} \in [0.9453, 1.0000]$, $M_{i\ne j} \le 0.0703$ (**5/5 `fam_a` deterministic checks PASS on OLMo-2**; on `fam_b`, stereo-to-polarity flip rate is `0.1589`). |
| **J2** | `OLMo-2` exact locked historical 2D tare `(0.5625, -0.1875)` replication on `180` strictly fresh halogen-benzene pairs (`360` mols, `0/900` L16 overlap) | `0.000100` | **`0.000400`** | **`PASS`** | **`exact3 = 98.61%` (`355/360`)**, **`both_correct = 97.22%` (`175/180`)**, `ortho = 97.50%`, `meta = 100.00%`, `para = 98.33%`; literal partner exchange **`exact3 = 0.83%`** (live-vs-exchange exact3 $p = 5.22\times 10^{-54}$), **`reversed_both_correct = 97.22%`** ($p = 1.12\times 10^{-15}$ vs `> 75%`); beats `untared 0.75` (`33.61%`), `untared 1.00` (`65.00%`), `tare_only` (`33.33%`), and 9,999 within-halogen permutations (`p = 0.0001`); `0` tile/unpatched/reversal mismatches. |
| **J3** | `Qwen` exact affine barycentric 2D rescue of missing `meta` class (`180` strictly fresh pairs) | `1.000000` | `1.000000` | **`FAIL_UNQUALIFIED`** | **Clean mechanistic falsification:** despite exact affine interpolation (`max_affine_interp_err = 2.83e-15`), `meta` occupied `0/289` grid points in Commit-1a (`QUAL = False`) and **`0/120` (`0.00%`)** real unseen `meta` molecules across ALL screened arms (`aff_screen_tare_live = 66.39%`, `eq_screen_tare_live = 66.39%`, `aff_nm_screen_tare_live = 66.39%`; `ortho = 99.17–100.00%`, `para = 99.17–100.00%`, `meta = 0.00%`). |
| **J4** | Interfering sequential Living `CliffordCLR` switching (`dK/dt != 0`) across `pol -> chem -> stereo`: `J4a` (mechanism) + `J4b` (CPU MSE) + `J4c` (downstream forced-choice steering-induced preference) | `1.000000` | `1.000000` | **`FAIL`** | **`J4a PASS` (16/16 switched; 24/24 all 3 phases)** · **`J4b FAIL` (`p = 1.000000`)** · **`J4c FAIL` (`p = 0.363281`)**. Phase 2 (`pol -> chem`) showed large living MSE reduction (`0.004309` vs `prev_env_frozen 0.010293` [`87/9`, `p = 1.82e-17`], `static_uniform 0.008557` [`84/12`, `p = 9.16e-15`], `shuffled_clr 0.007959` [`82/14`, `p = 3.62e-13`], `kta_static 0.004413` [`53/43`, `p = 0.1792`]). Phase 3 (`chem -> stereo`) beat `static_uniform` (`0.018894` vs `0.021622`, `68/28`, `p = 2.73e-05`) and lowered mean MSE vs `prev_env_frozen` (`0.019054`), but lost on living-arm component wins (`40/56`, `p = 0.9589`; Phase-2 carryover `w_stereo: 0.034 -> 0.177` is a candidate hypothesis), and failed mean improvement vs `kta_static` (`0.018666`) & `shuffled_clr` (`0.018762`, forcing gate `p = 1.0`). Downstream forced-choice `both_correct` showed only small non-significant shifts (`OLMo-2`: `77.60%` vs `76.56%`, `2/0/94`, `p = 0.25`; `Qwen`: `16.67%` vs `15.62%/15.10%`, `p = 0.3633`). |

---

## 2. Track A — Real 2D+3D Joint Compositional Steering & Subspace Geometry (`J1`)

### 2.1 Molecule-Blind Geometry (Commit-1a Receipt `5eb122fa...`)
- **4-axis rank-1 pairwise angles:** `Qwen = 82.72°–88.43°` (`min_eig = 0.8829`, `median = 0.9434`, `0` Löwdin floor activations across `4,512` tokens); `OLMo-2 = 82.94°–87.49°` (`min_eig = 0.8127`, `median = 0.8914`, `0` floor activations). Random-direction reference in $\mathbb{R}^D$: rank-1 median `89.35°–89.42°`, rank-3 min-angle median `87.61°–87.70°` vs actual rank-3 min-angles `78.44°–84.53°` (`Qwen`) and `79.15°–85.85°` (`OLMo-2`).
- **Synthetic 8-way joint FC (`stack_cr_ortho`, 12 templates = 6 orders × `fam_a`/`fam_b`):**
  - `OLMo-2`: **`100.00%`** (`96/96`; `fam_a = 100.0%`, `fam_b = 100.0%`, vs `stack_add = 87.5%`).
  - `Qwen`: **`38.54%`** (`37/96`; `fam_a = 54.2%` [`pol = 95.8%`, `chem = 100.0%`, `ring3d = 58.3%`], `fam_b = 22.9%` [`pol = 39.6%`, `chem = 58.3%`, `ring3d = 89.6%`]).
- **Optional 3D vector-tare free gen:** `UNAVAILABLE` on both models (`Qwen = 1/8`, `OLMo-2 = 3/8`).

### 2.2 Held-Out Real-Molecule Evaluation (`96` Unseen 3D Ring Pairs = `192` Mols)

| Recipient | Family | `joint8` ($\Delta\text{lp}$) | `both_correct` | `pol` (TPSA proxy) | `chem` (ring N/O) | `ring3d` (`cis/trans`) | Raw-lp `joint8` | Unpatched `joint8` | GPU Reassign Range (4 runs) | Perm-9999 $p$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`OLMo-2`** | `fam_a` | **`0.8151`** | **`0.7760`** | `0.8151` | **`1.0000`** | **`1.0000`** | `0.3776` | `0.1250` | `0.1849–0.2813` (max $p \approx 9.13\times 10^{-12}$) | `0.0001` |
| **`OLMo-2`** | `fam_b` | **`0.8281`** | **`0.7656`** | `0.8281` | **`1.0000`** | **`1.0000`** | — | — | — | — |
| **`Qwen`** | `fam_a` | `0.4609` | `0.1667` | `0.7552` | **`1.0000`** | `0.6224` | `0.1536` | `0.1250` | `0.1068–0.1927` (max $p \approx 6.75\times 10^{-12}$) | `0.0001` |
| **`Qwen`** | `fam_b` | `0.2292` | `0.0312` | `0.4323` | `0.5885` | `0.8854` | — | — | — | — |

- **Physical GPU replay equivalence:** `replay_equiv_max_err = 0.00e+00` across ALL 8 runs (4 per model), demonstrating zero observed cross-row batch interference across the tested reassignments on Apple Silicon MPS.
- **Clause-order stratum advantage over unpatched:** Strictly positive across ALL 6 clause orders (`order_0..5`) in both combined primary+reverse strata (`OLMo-2`: `+0.6094` to `+0.8125`; `Qwen`: `+0.2500` to `+0.3906`) and exact primary-order slices (`OLMo-2`: `+0.5938` to `+0.8125`; `Qwen`: `+0.1562` to `+0.5625`).
- **Real-molecule $3\times 3$ surgical single-dial flip matrices $M_{ij}$ (`fam_a`, rows = flipped input `{pol, chem, stereo}`, cols = output bit changed `{pol, chem, stereo}`):**
  - **`OLMo-2` (`fam_a`):** `[[0.9453, 0.0000, 0.0052], [0.0703, 1.0000, 0.0000], [0.0469, 0.0000, 0.9974]]` · counterfactual target acc `[0.8021, 1.0000, 0.9974]` · continuous score shift `[[0.2104, 0.0183, 0.0301], [0.0283, 0.3066, 0.0603], [0.0179, 0.0114, 0.2881]]`. (`fam_b`: `[[0.8255, 0.0000, 0.0078], [0.0573, 1.0000, 0.0000], [0.1589, 0.0000, 1.0000]]`).
  - **`Qwen` (`fam_a`):** `[[0.6536, 0.0026, 0.6198], [0.2396, 1.0000, 0.2161], [0.1979, 0.0000, 0.2943]]` · counterfactual target acc `[0.7578, 1.0000, 0.5885]` · strong downstream nonlinear cross-talk (`M_{pol, stereo} = 0.6198`) despite near-orthogonal layer-21 frames (`min_eig = 0.8829`).

---

## 3. Track B — 2D Simplex Vector Prompt Taring (`J2` & `J3`)

### 3.1 `J2` — `OLMo-2` Exact Replication on `180` Strictly Fresh Benzene Pairs (`PASS`, $p_{\mathrm{Holm}} = 0.0004$)

| `OLMo-2` Arm (`gen_term_direct`, `360` mols) | `parsed` | `exact3` | `both_correct` | `rev_both_correct` | `ortho` | `meta` | `para` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`eq_hist_tare_live` (locked `(0.5625, -0.1875)`, $\alpha=0.75$)** | `1.0000` | **`0.9861`** | **`0.9722`** | `0.0000` | `0.9750` | **`1.0000`** | `0.9833` |
| `aff_screen_tare_live` (screened `[0.75, 0.0]`, $\alpha=0.75$) | `1.0000` | **`0.9889`** | **`0.9778`** | `0.0000` | **`1.0000`** | **`1.0000`** | `0.9667` |
| `aff_nm_screen_tare_live` (norm-matched affine, `[0.75, 0.0]`) | `1.0000` | **`0.9889`** | **`0.9778`** | `0.0000` | **`1.0000`** | **`1.0000`** | `0.9667` |
| **`eq_hist_tare_partner_exch` (primary causal control)** | `1.0000` | `0.0083` | `0.0000` | **`0.9722`** | `0.0000` | `0.0083` | `0.0167` |
| `eq_hist_tare_cal_swap` (secondary diagnostic) | `1.0000` | `0.0111` | `0.0000` | `0.9667` | `0.0000` | `0.0250` | `0.0083` |
| `eq_untared_100` ($\alpha=1.00$) | `1.0000` | `0.6500` | `0.3611` | `0.0000` | `0.8500` | `1.0000` | `0.1000` |
| `eq_untared_075` ($\alpha=0.75$) | `1.0000` | `0.3361` | `0.0000` | `0.0000` | `0.0000` | `1.0000` | `0.0083` |
| `eq_hist_tare_only` (constant tare, `tile_mismatch_60 = 0`) | `1.0000` | `0.3333` | `0.0000` | `0.0000` | `0.0000` | `1.0000` | `0.0000` |

- **All 11 constituent `J2` p-values passed (`max p = 0.0001`, Holm-4 `p = 0.0004`):** `exact3 > 85%` (`1.36e-09`), `both_correct > 75%` (`1.12e-15`), `ortho > 75%` (`4.66e-11`), `meta > 75%` (`1.02e-15`), `para > 75%` (`2.96e-12`), `vs_untared_075` (`2.61e-54`), `vs_untared_100` (`1.93e-34`), `vs_tare_only` (`2.61e-54`), `vs_partner_exch` (`5.22e-54`), `rev_both_correct > 75%` (`1.12e-15`), `perm_9999` within-halogen (`0.0001`; null mean `0.5484`).
- **Consistency controls (`det_ok = true`):** `unpatched.tile_mismatch_unpatched = 0`, `eq_hist_tare_only.tile_mismatch_60 = 0`, `eq_hist_tare_live_rev_mismatch = 0`.
- **Track B CPU kernel diagnostic:** `fourth_root_replication` (`exact3_offline = 0.991667`, `pair_acc_offline = 1.000000`) == `single_sqrt_conventional` (`exact3_offline = 0.991667`, `pair_acc_offline = 1.000000`).

### 3.2 `J3` — `Qwen` Affine Barycentric Rescue (`FAIL_UNQUALIFIED`, $p_{\mathrm{Holm}} = 1.0000$)

| `Qwen` Arm (`gen_term_direct`, `360` mols) | `parsed` | `exact3` | `both_correct` | `rev_both_correct` | `ortho` | `meta` | `para` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `aff_screen_tare_live` (`[0.1875, 0.0]`, non-qualified fallback) | `1.0000` | `0.6639` | `0.3278` | `0.0000` | `1.0000` | **`0.0000`** | `0.9917` |
| `aff_nm_screen_tare_live` (`[0.1875, 0.0]`, norm-matched) | `1.0000` | `0.6639` | `0.3278` | `0.0000` | `1.0000` | **`0.0000`** | `0.9917` |
| `eq_screen_tare_live` (`[0.1875, 0.0]`, non-qualified fallback) | `1.0000` | `0.6639` | `0.3333` | `0.0000` | `0.9917` | **`0.0000`** | `1.0000` |
| `aff_untared_075` | `1.0000` | `0.6111` | `0.2611` | `0.0000` | `0.8333` | **`0.0000`** | `1.0000` |
| `eq_untared_075` | `1.0000` | `0.3361` | `0.0056` | `0.0000` | `0.0083` | **`0.0000`** | `1.0000` |
| `eq_untared_100` | `1.0000` | `0.6639` | `0.3278` | `0.0000` | `1.0000` | **`0.0000`** | `0.9917` |
| `aff_screen_tare_partner_exch` | `1.0000` | `0.1694` | `0.0000` | `0.3278` | `0.0083` | **`0.0000`** | `0.5000` |
| `aff_screen_tare_only` | `1.0000` | `0.3333` | `0.0000` | `0.0000` | `0.0000` | **`0.0000`** | `1.0000` |

---

## 4. Track C — Sequential Interfering Living `CliffordCLR` Switching (`J4`)

### 4.1 `J4a` Mechanism Audit (`PASS` — 16/16 Switched, 24/24 All Phases)
- **Phase 1 (`pol`, entry `[0.333, 0.333, 0.333]` → end `[0.427, 0.248, 0.325]`):** $\Delta F = +0.0016$, target weight rise `+0.093606`, kernel motion `0.074316`, calibration deletion RMS `0.131616` (8/8 PASS).
- **Phase 2 (`chem`, entry `[0.427, 0.248, 0.325]` → end `[0.011, 0.956, 0.034]`):** $\Delta F = +0.3204$, target weight rise `+0.707832`, kernel motion `0.833925`, calibration deletion RMS `0.025068` (8/8 PASS).
- **Phase 3 (`stereo`, entry `[0.011, 0.956, 0.034]` → end `[0.013, 0.811, 0.177]`):** $\Delta F = +0.0164$, target weight rise `+0.143131`, kernel motion `0.253400`, calibration deletion RMS `0.020486` (8/8 PASS).

### 4.2 `J4b` Held-Out CPU Component MSE (Exact 6-Decimal Table; `FAIL` Overall, $p = 1.0000$)

*Note: Win/loss counts denote living-arm component wins vs living-arm component losses (`tol = 1e-12`). Any comparison where `living_clr` fails to achieve a strictly positive mean MSE reduction sets its gate p-value to `1.000000` by preregistered design.*

| Arm (fixed ridge $\lambda = 0.05$) | Phase 1 (`pol`) MSE | Phase 2 (`chem`) MSE | Phase 3 (`stereo`) MSE | Phase 2 Living Wins/Losses ($p$) | Phase 3 Living Wins/Losses ($p$) |
|---|---:|---:|---:|---|---|
| **`living_clr` (`dK/dt != 0`)** | `0.560965` | **`0.004309`** | `0.018894` | *(reference)* | *(reference)* |
| `prev_env_frozen` | `0.551752` | `0.010293` | `0.019054` | **`87/9`, $p = 1.82\times 10^{-17}$** | `40/56`, $p = 0.958903$ (mean $\Delta = +0.000160$) |
| `static_uniform` | `0.551752` | `0.008557` | `0.021622` | **`84/12`, $p = 9.16\times 10^{-15}$** | **`68/28`, $p = 2.73\times 10^{-5}$** |
| `kta_static` | `0.590276` | `0.004413` | `0.018666` | `53/43`, $p = 0.179199$ | `40/56`, $p = 1.000000$ *(mean $\Delta < 0$)* |
| `shuffled_clr` (plasticity-isolated) | `0.515643` | `0.007959` | `0.018762` | **`82/14`, $p = 3.62\times 10^{-13}$** | `45/51`, $p = 1.000000$ *(mean $\Delta < 0$)* |
| `shuffled_clr_full_shuf` | `1.182405` | `1.136302` | `1.431660` | — | — |
| `direct_single_channel` | `0.583235` | `0.004112` | `0.018667` | *(oracle single-channel)* | *(oracle single-channel)* |
| `restarted_clr` | `0.560965` | `0.004307` | `0.020115` | — | — |
| `shadow_initial_gradient` | `0.578949` | `0.004194` | `0.018743` | — | — |
| `ring_atom_inventory_ceiling` | — | `0.000000` | — | *(elementary ceiling)* | — |

- **Final-state retention (`w_final = [0.0127, 0.8106, 0.1767]`):** held-out MSE = `pol 0.547857`, `chem 0.004662`, `stereo 0.018894`.

### 4.3 `J4c` Downstream Forced-Choice Steering-Induced Preference (`fam_a`, `FAIL`, $p = 0.363281$)
- **`OLMo-2` (`p1held` switching isolation):** `living_clr` `both_correct = 0.7760` (`joint8 = 0.8151`) vs `prev_env_frozen = 0.7656` (`2/0/94`, `p = 0.2500`), `static_uniform = 0.7656` (`2/0/94`, `p = 0.2500`), `kta_static = 0.7656` (`2/0/94`, `p = 0.2500`), `shuffled_clr = 0.7656` (`2/0/94`, `p = 0.2500`). Under `comparisons_native`, `living_clr` (`0.7760`) beat `kta_static_native` (`0.7240`, `8/1/87`, exploratory nominal `p = 0.019531`).
- **`Qwen` (`p1held` switching isolation):** `living_clr` `both_correct = 0.1667` (`joint8 = 0.4609`) vs `prev_env_frozen = 0.1562` (`5/3/88`, `p = 0.363281`) and `static_uniform = 0.1510` (`6/3/87`, `p = 0.253906`).

---

## 5. Archived Exploratory Boundaries & Permanent Negative Custody
- **Frontier 1 (13B/14B `T4` literal CIP `R/S` viewpoint reversal):** `0/6` bilateral on both `Qwen2.5-14B-Instruct` and `OLMo-2-13B-Instruct` (`results/molecular_3d_reconstructed/frontiers_probe/frontiers_receipt.json`, SHA-256 `f7ea4a1cd358e6b21aacad9b782f3149d737b7ef36620ae5c6a13d8c2a2d5768`).
- **Frontier 3 (digit-free 3-level 3D ring puckering):** Binary 2-tier lexical step on `puck_direct_1`, zero clean 3-tier monotonic ladder on either 7B recipient.
- **M3D-27 Confirmatory Negatives Preserved in Full:** `J1` dual-recipient fail (`Qwen` `38.54%` synth / `46.09%` real `fam_a` / `0.6198` cross-talk + `OLMo-2` `pol` `p = 0.3138`), `J3` `FAIL_UNQUALIFIED` (`Qwen` `meta = 0/289` grid and `0/120` real across exact affine & equilateral), `J4` compound fail (`J4a PASS`, `J4b FAIL` on Phase 3 & `kta_static`, `J4c FAIL` with limited non-significant downstream forced-choice shifts; Phase-2 carryover and margin saturation are retained solely as unestablished hypotheses), optional 3D vector-tare `UNAVAILABLE` on both models, `gen_spatial_open` `QUAL = False` on both models.

---

## 6. Sealed SHA-256 Receipt Manifest (`results/molecular_3d_reconstructed/joint3d01/receipts.sha256`)

| Artifact | SHA-256 |
|---|---|
| `cohort_bundle.npz` | `c494df3dd4a0fd7396eb7ed136851976c98f51685432981ebdcf40cf07b6f7fa` |
| `cohort_lock.json` | `cd4a1dbc54dcac4ee2d22a8c8c5a12b6bf9e7e7e2866cf6a0079c87ddc3ca41e` |
| `doses_bundle.npz` | `d4223766762de950c84c4e1c4870d0bf58e193522fc6b575a7f1e65cf044578c` |
| `doses_bundle_commit2a_superseded.npz` | `344fcbe201fb7b0bfa0bff675a0407ac40832350145b9a01d072c04c0fab00be` |
| `joint3d_screen_receipt.json` | `5eb122fa24bd9ba8c4c172d132fc4ef1289060924225ba6c037d3cbc8a700448` |
| `raw/gpu_meta.json` | `934ad5213403c9eb8842266259504e4a76dd09f37111e0e0007c8e9e58511b2f` |
| `raw/track_a_fc_olmo2.npz` | `0bca9eefecae6f5ed4699cdac0aa11fe30be8f5f32d6a5932950b9f0455c545f` |
| `raw/track_a_fc_qwen.npz` | `bf5b4af94814db79a5ef339cce3c89b3ba35b2d92541db0fdac9905fee78810a` |
| `raw/track_b_fg_olmo2.json` | `bd4dcce2728def8aa30eac15e0cd03278724e6813ced1677deec630b670e4a88` |
| `raw/track_b_fg_qwen.json` | `a440612d4db8380d96cb4b825a1d0c7b3ea9f41a79da73d89af7dfbed67df079` |
| `summary.json` | `8fb725a489e82af88973ed1987b7f6f370fcfa12838c85d5e9d79882c8988888` |
