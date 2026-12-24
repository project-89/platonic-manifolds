# M2D-L20 Preregistration Protocol — 3-Layer Compositional Multi-Axis Molecular Atlas & 7B → 13B/14B Cross-Family Scaling

- **Study ID:** `M2D-L20` (`molecular_2d_compositional_atlas`)
- **Evidence Tier:** `HYPOTHESIS` *(empirical ceiling upon completion: `PRELIMINARY / EXPLORATORY`; zero neural networks, zero backpropagation, and zero text/word features in the molecular substrate; frozen Apache-2.0 instruction-tuned language models evaluated strictly as external recipients of analytical geometric steering)*
- **Parent Chain:** `E7c` → `I5` → `M2D-L11` → `M2D-L13` → `M2D-L14` → `M2D-L15` → `M2D-L16` → `M2D-L17` → `M2D-L18` → `M2D-L19A` & `M2D-L19B` → **`M2D-L20`**

---

## 1. Scientific Questions & Scope Precision

Earlier experiments (`M2D-L14`–`M2D-L19B`, `M2D-L19A`) established single-axis causal steering of relative 2D ring layout across frozen 7B language models. **M2D-L20** tests whether three distinct physical layers of our cross-modal atlas — **calibrated strictly independently on single-axis prompts (zero combinatorial examples ever shown during calibration)** — can be **stacked simultaneously** into one composite geometric intervention across **four frozen instruction-tuned models spanning two independent model families and a 2× scale jump (`7B` → `13B/14B`)**, while establishing a modular plug-in interface ready to absorb 3D stereochemistry (`cis/trans`, `chiral`) channels:

1. **Block 0 (`G_CLR` — Living Multi-Channel `CliffordCLR`, `dK/dt ≠ 0`):** Across four pure-physics kernel channels (`K_chem`, `K_pol`, `K_layout`, plus isotropic nuisance `K_noise`), does scale-invariant relative-floor conserved-budget Bessel-mobility living CLR (`dK/dt ≠ 0`, midpoint-certified `256` vs `512` steps, zero clipping/renormalization) autonomously discover the active physical channel in all three environments (`env_chem`, `env_pol`, `env_layout`), beat static uniform and regularization-only baselines on held-out `L20_TEST` MSE, and dynamically melt out of a prior attractor under environmental switching (`env_chem → env_pol → env_layout`)?
2. **Block A (`Subspace Orthogonality & 7B → 13B/14B Scaling`):** When Layer-2 ring chemistry (`C`, 1D), Layer-3 polarity (`P`, 1D), and Layer-4 ring layout (`L`, 2D) are calibrated strictly separately inside frozen models, what are their exact pairwise principal angles $\theta(B_C, B_P)$, $\theta(B_C, B_L)$, $\theta(B_P, B_L)$, and do larger models (`13B/14B`) separate physical layers more orthogonally than `7B` models?
3. **Block B (`Zero-Shot 8-Way Compositional Forced Choice`, Two-Tier Gates `C1`–`C4` & Mechanism Factorial `M1`–`M4`):** Can a stacked multi-axis pure-physics intervention pick the **1 exact joint description out of 8 unseen multi-clause combinations (`chance = 12.50%`)** across **4 cyclically permuted clause orderings** (`C-P-L`, `L-C-P`, `P-L-C`, `C-L-P`), beat every single-axis ablation (`only_C`, `only_P`, `only_L`), exhibit **3×3 surgical single-dial causal independence** (flipping ONE dial flips ONLY that dial), and disentangle **Clause Routing** vs. **Symmetric Löwdin Orthogonalization** in an exact per-`(molecule, token)` float32 L2 norm-matched `2 × 2` factorial?
4. **Block C (`Compositional Closed-Loop Free Generation`):** On `240` stratified brand-new molecules (`120` pairs), can stacked multi-axis steering guide greedy closed-loop free generation across both a **zero-hint open prompt (`fg_comp_open`)** and an explicitly disclosed **option-naming prompt (`fg_comp_direct`)**, and does scaling from `7B` to `13B/14B` improve simultaneous multi-trait exactness (`exact_2of3`, `exact_3of3`)?

**Scope precision:** All three modular pure-physics molecular channels are explicitly constructed, atom-order-invariant (`<= 1e-10`) graph-physics operators (zero neural networks, zero text, zero RDKit `CalcTPSA`/`MolLogP` lookup calls inside `K_pol`; `K_layout` explicitly computes aromatic 6-ring cyclic/spectral observables). Accordingly, passing gates establish **causal zero-combination compositional transfer of explicitly computed multi-layer molecular geometry**, not unsupervised rediscovery of chemical concepts from scratch.

---

## 2. Frozen Models (Symmetric 2-Family × 2-Scale Ladder)

All four checkpoints are first-party Apache-2.0 instruction-tuned models evaluated in native `bfloat16` (`attn_implementation="sdpa"`, `allow_tf32=False`, exact `batch_size = 60`), verified at runtime against all `21` pinned HuggingFace `safetensors` SHA-256 digests embedded in `run_gpu.py`:

| Key | Model | Pinned HF Revision | Layers / Hidden | Primary Cut (75%) | Shards |
|---|---|---|---:|---:|---:|
| `qwen7` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `28` / `3584` | `cut21` | `4` |
| `olmo7` | `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1ae01581f270116362ee4aa1b97f4c84` | `32` / `4096` | `cut24` | `3` |
| `qwen14` | `Qwen/Qwen2.5-14B-Instruct` | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` | `48` / `5120` | `cut36` | `8` |
| `olmo13` | `allenai/OLMo-2-1124-13B-Instruct` | `3a5c85baefbb1896a54d56fe2e76c0395627ddf4` | `40` / `5120` | `cut30` | `6` |

---

## 3. Strictly Disjoint Brand-New `2 × 2 × 3` Compositional Cohort (`L20_COMP_FRESH`)

- **Complete Exclusion Universe:** All historical connectivity keys (`135,552+`) and carbon-skeleton scaffolds (`116,804+`) across `M2D-L1`–`M2D-L19B` (including `L16_FRESH`, `L18_BROADER` anchors/cal/test, and all `900` `L19_BROADER_FRESH` pairs) are excluded before deterministic SHA-256 mining over the `22` pinned PubChem shards (`shard_020..shard_041`).
- **Exact `12`-Cell Grid (`ring_chem × polarity × layout_contrast`):**
  - `ring_chem`: `benzene` (`C6` aromatic 6-ring, balanced strictly at `10` `methyl` + `15` `methoxy` per cell in BOTH `nonpolar` and `polar` so zero sub-family skew enters polarity) vs. `pyridine` (`C5N` heteroaromatic 6-ring, `25` `pyridyl` per cell). Strict cross-family motif uniqueness (`methyl ∪ methoxy ∪ pyridyl`), zero halogens, non-stereogenic attachment roots, `14 <= Heavy <= 34`.
  - `polarity`: `nonpolar` (`TPSA <= 45.0 Å²` and `MolLogP >= 2.2`) vs. `polar` (`TPSA >= 80.0 Å²` and `MolLogP <= 1.8`) — wide `>= 35 Å²` TPSA gap, verified identical polarity bin across both isomers of every positional pair.
  - `layout_contrast`: exact formula- and mass-matched positional-isomer pairs (`max_mass_error_da <= 1e-12`) across `2-3`, `2-4`, and `3-4`.
- **Disjoint Splits:**
  - `L20_CAL`: `25` pairs/cell × `12` cells = `300` pairs (`600` molecules, `10 × batch_size 60`).
  - `L20_TEST`: `25` pairs/cell × `12` cells = `300` pairs (`600` strictly unseen molecules, `10 × batch_size 60`; zero shared keys or carbon-skeleton scaffolds with `L20_CAL` or `L1..L19B`).
  - `L20_FG_SUBSET`: first `10` pairs/cell × `12` cells = `120` stratified test pairs (`240` molecules, `4 × batch_size 60`), balanced strictly at `4` `methyl` + `6` `methoxy` per benzene cell (`24` `methyl` + `36` `methoxy` + `60` `pyridyl` total).

---

## 4. Pure-Physics Molecular Channels & Living-vs-Static Controls

1. **`K_chem` (`Layer 2`, 16D → 24D manifold):** Aromatic 6-ring elemental & Pauling-electronegativity-weighted normalized Laplacian spectrum (strictly local to aromatic 6-rings; identically invariant `<= 1e-12` within positional-isomer pairs; `24D` sits strictly inside the positive non-degenerate spectral band).
2. **`K_pol` (`Layer 3`, 20D → 64D manifold):** Pure atomic-graph Pauling electronegativity excess, bond-polarity L1/L2 norms, graph H-bond donor/acceptor counts, and normalized graph-Laplacian heat-kernel diffusion at `t ∈ {0.5, 2.0}` (zero `CalcTPSA`/`MolLogP` calls, zero ring-arc distances).
3. **`K_layout` (`Layer 4`, `K_topo_ring_spectral` → 256D manifold):** Proven zero-knob `M2D-L19B` operator `0.25*(T_AP_cnt + T_TT_cnt + S_glob + S_ring_spec)` computed strictly over canonicalized unlabeled molecular graphs (verified `<= 1e-10` atom-order invariant across all `600` calibration molecules).
4. **`K_unified` (`256D` single shared manifold):** `(K_chem + K_pol + K_layout) / 3`.
5. **Canonical row-order-invariant living (`dK/dt ≠ 0`) vs. end-to-end static spectral (`dK/dt = 0`):** Every manifold sorts calibration anchors by a strictly label-independent canonical graph SHA-256 key prior to numerical settlement & insertion (restoring requested row order afterward), settles anchors via both the spectral alignment-dispersion optimization objective $I_\phi(Z)\sqrt{\mathrm{PR}(Z)}$ (distinct from free coherence capital in `INTELLIGENCE_CONJECTURE.md`, which retires the historical alignment-times-richness score as capital of record) + 8-step Bessel CLR (`live`) and pure top-`D` spectral eigenvectors (`static_e2e`, `clr_steps = 0`) using exact tie-symmetric top-`K_NN` weighting, exact Moré–Sorensen hard-case sphere solving, and leave-pair-out masking for calibration queries.

---

## 5. Single-Axis Calibration, 2×2 Stacking Factorial & Wording Disjointness

- **Single-axis prompts (`AXIS_CAL_PROMPTS`):** Each axis (`chem`, `pol`, `layout`) is calibrated strictly on its own single-axis user prompt + `6` generic prose clauses (`18` total) inside `apply_chat_template` (`m = 0` header weight exact `0.0`). Automated checks enforce zero calibration-term leaks (`benzene`, `pyridine`, `polar`, `nonpolar`, `hydrophilic`, `hydrophobic`, `ortho`, `meta`, `para`, `1,2`, `1,3`, `1,4`) and **exact `0` 2-gram and `0` 3-gram overlap** between the `18` generic atlas clauses and all `4` unseen multi-clause evaluation templates (`comp_1..comp_4`, cyclically ordered `C-P-L`, `L-C-P`, `P-L-C`, `C-L-P`).
- **Balanced Unified Clause Gate (`G_a(t)`):** Unified cosine softmax ($\tau = 10.0$) over all `3` axes' generic clauses with exact $-\log N_a$ log-prior offset so every axis has exact `1/3` uniform prior weight regardless of tokenizer differences.
- **Exact Norm-Matched `2 × 2` Compositional Stacking Factorial ($\alpha_{\text{primary}} = 0.50$, $\gamma_{\max} = 4.0$):**
  - `stack_clause_routed` (Primary): $\Delta h_{\text{cr}}(t, x) = \alpha \sum_{a} 3 G_a(t)\,\Delta h_a(t, x)$ with calibration-only norm restoration $\gamma_a(t)$.
  - `stack_add`: $\sum_a \Delta h_a(t, x)$ rescaled in float64 at every `(molecule, token)` to exact float32 L2 norm of `stack_clause_routed` (`<= 5e-6` relative tolerance `| ||v|| - ||v_ref|| | / max(||v_ref||, 1.0)`, plus unrescaled `stack_add_raw`).
  - `stack_ortho`: Order-invariant **subspace-preserving symmetric Löwdin orthogonalization** $U_\perp(t) = M(t)(M(t)^\top M(t))^{-1/2}$ of local molecule-independent frames $[d_C(t), d_P(t), Q_L(t)] \in \mathbb{R}^{d \times 4}$, preserving any out-of-subspace layout component strictly orthogonal to $\operatorname{span}(U_\perp(t))$ (zero projection artifact when axes are already orthogonal), matched to exact float32 L2 norm of `stack_clause_routed` (`<= 5e-6` relative tolerance enforced at runtime across both preflight and full scoring/generation).
  - `stack_cr_ortho`: Clause-routed + Löwdin orthogonalized, matched to exact float32 L2 norm of `stack_clause_routed`.
- **Controls:** `unpatched`, `only_C`, `only_P`, `only_L`, surgical single-dial swaps (`swap_C_only`, `swap_P_only`, `swap_L_only`), `4` full-axis sign-flip shuffles (`shuf_0..3`), `static_e2e`, `unified_live`, `unified_static`, `desc_15d`, and batch-60 tiled `oracle_12`.

---

## 6. Preregistered Gates (`N_BOOT = 9999`, Stratified Whole-Pair 95% CIs, Seeds `20261225` Block B / `20261236` Block C)

- **Gate `G_CLR` (CPU Living Multi-Channel Discovery & Switching):** PASS iff all 3 environments are midpoint-certified (`dx_inf <= 1e-4`, `dF <= 1e-6`, budget residual `<= 1e-10`), living CLR discovers the true top physical channel in `3/3` environments, beats both `static_uniform` and `static_reg_only` on held-out `L20_TEST` MSE in `3/3` environments, and recovers the new channel while beating `wrong_env_frozen` MSE across a continuous 3-stage environmental trajectory (`env_chem → env_pol → env_layout`, carrying the melted `env_pol` endpoint directly into `env_layout`).
- **Gates `C1_qwen7`, `C2_olmo7`, `C3_qwen14`, `C4_olmo13` (Two-Tier Compositional 8-Way Forced Choice on `stack_clause_routed`):**
  - **Tier 1 (`CAUSAL_COMPOSITIONAL_SIGNAL`, 10/10 checks):** (1) `joint_8way` CI lower `> 25.0%` (`> 2×` random `12.5%`); (2) beats `unpatched` (CI lower `> 0`); (3) beats replicate-wise max of `4` shuffles (`W @ primary - max_s(W @ shuf_s)`, CI lower `> 0`); (4–6) beats ALL THREE single-axis ablations `only_C`, `only_P`, `only_L` (CI lower `> 0`); (7) all 3 marginal accuracies `acc_C`, `acc_P`, `acc_L` have CI lower `> 52.0%`; (8–10) all 3 surgical single-dial swaps drop their target axis by `> +10.0 pp` (CI lower) AND `acc_L` strictly beats `desc_15d` (CI lower `> 0`).
  - **Tier 2 (`FULL_COMPOSITIONAL_MASTERY`, all 10 Tier-1 + 5 Mastery checks):** (11) `joint_8way` CI lower `>= 40.0%`; (12) gain over `unpatched` CI lower `>= +15.0 pp`; (13) all `4/4` cyclically permuted clause orderings individually clear `joint_8way > 30%` and all 3 marginals `> 55%`; (14) `3 × 3` surgical factor independence ($\Delta_{a \to a} > 15\text{ pp}$ and $\Delta_{a \to a} > 3 \max_{b \neq a}|\Delta_{a \to b}|$ for all $a \in \{C, P, L\}$); (15) all `4/4` `(ring_chem × polarity)` strata clear `joint_8way > 30%`.
- **Block C Free-Generation Two-Tier Gates (`fg_comp_open` zero-hint & `fg_comp_direct` option-naming, `first_sentence` scope, greedy `42` tokens):**
  - **Tier 1:** `exact_2of3` beats `unpatched` (95% CI lower `> 0`) AND `>= 2/3` axes show surgical swap reversal (95% CI lower `> +2.0 pp` on `c_exact`, `p_exact`, and `l_pdisc` respectively).
  - **Tier 2:** Tier 1 PLUS `exact_3of3` CI lower `> 25.0%` (`> 3×` 12-class chance `8.33%`) AND all `3/3` axes show surgical swap reversal (`c_exact`, `p_exact`, `l_pdisc`).
- **Preflight Parity Requirement:** Exact `0.0` zero-alpha error in both forced-choice and cached free-gen (`fg_zero_alpha_step1_logit_err == 0.0`, `fg_zero_alpha_mismatches_2step == 0`), `tail_vs_full <= 1e-4`, `max_tile_copy_spread <= 1e-6`, `max_rel_norm_match_err <= 5e-6`, `fg_oracle_tile_mismatches_6step == 0`, and matched-backend (`SDPBackend.MATH` on CUDA) 6-step closed-loop KV-cached vs uncached parity calibrated against the unhooked BF16 GEMV-vs-GEMM cache noise floor (`active_cached_vs_uncached_step1_max_logit_err <= 1e-4` and `0` token mismatches on CPU; `<= max(0.50, 2 * unhooked_step1_max_logit_err + 0.125)` on CUDA BF16) across every executed model.
