# M2D-L19B — Pure-Physics Ring-Spectral Zero-Halogen Graph Geometry, Concrete Site-Neutral Calibration, & Fresh Confirmatory Broader-Scaffold Transfer

**Evidence tier:** `PRELIMINARY / EXPLORATORY` (`L18_BROADER` apples-to-apples 2x2 replay) + **strictly fresh confirmatory zero-halogen generalization panel (`L19_BROADER_FRESH`)**  
**Parent chain:** `M2D-L8` -> `M2D-L9` -> `M2D-L11` -> `M2D-L13` -> `M2D-L14` -> `M2D-L15` -> `M2D-L16` -> `M2D-L17` -> `M2D-L18` -> **`M2D-L19B`**

**Frozen recipients (two architecturally and tokenizer-distinct first-party Apache-2.0 base model families, exact pinned revisions):**
1. **`Qwen/Qwen2.5-7B`** (`Qwen2ForCausalLM`, BF16, `sdpa`, 28 layers, `d = 3584`, revision `d149729398750b98c0af14eb82c78cfe92750796`, 75%-depth layer **`cut21`**).
2. **`allenai/OLMo-2-1124-7B`** (`Olmo2ForCausalLM`, post-norm + QK-norm, cl100k BPE tokenizer, BF16, `sdpa`, 32 layers, `d = 4096`, revision `7df9a82518afdecae4e8c026b27adccc8c1f0032`, 75%-depth layer **`cut24`**).

**Operating Constants & Statistics:** `LAM_DIFF = 0.05` (exact historical continuity), `TAU_PRIMARY = 10.0`, `ALPHA_PRIMARY = 0.75`, `GAMMA_MAX = 4.0` (with **zero gamma clipping enforced**, `total_capped == 0`), `SEED = 20261224`, `N_BOOT = 9999`, exact matched `batch_size = 60` (`max_tile_copy_spread <= 1e-6`), exact per-`(molecule, token)` float32 norm matching (`max_norm_err <= 1e-5`).  
**Primary routing policy:** **`dyn_post_only`** (`t >= colon + 1`, $\mathcal{M} = \{m \ge 1\}$), reflecting the `M2D-L18` deconfounded factorial finding that dropping the colon patch avoids unaligned colon interference while preserving pure dynamic post-colon frame transport (`dyn_with_colon` is retained as a matched diagnostic arm).

---

## 1. Scientific Motivation & Pure-Physics Diagnosis

In `M2D-L18`, the halogen-anchored 2D graph kernel (`K_topo`) achieved `99.61% ind / 100.00% paired` offline 2D ridge accuracy on `L16_FRESH`, whereas the first-pass halogen-independent kernel `K_topo_general` (`0.40*T_AP_binary + 0.20*T_TT_binary + 0.20*S_path + 0.20*S_resist`) attenuated to `~67–69% ind / ~83% paired` (`methoxy > methyl > pyridyl`) on `L18_BROADER` AND was paired with an overly abstract wording (`"two functional sites in the {ortho|meta|para} orientation"`) that induced 3D cis/trans ambiguity and a weak `41.7%–60.4%` text oracle.

Two distinct pure-physics bottlenecks explained the molecular attenuation on 20–40 heavy-atom multi-ring scaffolds:
1. **Binary fingerprint saturation:** Moving one substituent on a large multi-ring molecule changes bond counts rather than flipping already-saturated 2048-bit binary AtomPair/Torsion bits.
2. **Absence of cycle-intrinsic ring-spectral invariants:** Averaging shortest paths and effective resistances across all $\binom{N}{2}$ atom pairs dilutes a 1–2 bond shift on a single peripheral aromatic ring by $\sim 1/N$.

### 1.1 Zero-Knob Universal Pure-Physics Kernel (`K_topo_ring_spectral`) & Scientific Scope
`M2D-L19B` introduces a **100% general, unsupervised, label-blind, atom-order-invariant, zero-knob** 2D graph operator on an arbitrary molecular graph $G = (V, E, Z)$ — zero neural networks, zero backpropagation, zero family branches, zero halogen rules, zero SMILES/IUPAC text peeking, and zero reliance on molecular weight, formula, or `BertzCT`:

$$K_{\text{ring-spec}}(G, G') = \frac{1}{4} T_{\text{AP-cnt}}(G, G') + \frac{1}{4} T_{\text{TT-cnt}}(G, G') + \frac{1}{4} S_{\text{glob}}(G, G') + \frac{1}{4} S_{\text{ring-spec}}(G, G'),$$

where:
1. **$T_{\text{AP-cnt}}, T_{\text{TT-cnt}}$:** Exact Mercer continuous Tanimoto similarity $\frac{x^\top y}{\|x\|_2^2 + \|y\|_2^2 - x^\top y}$ on square-root count vectors of `AtomPair` (2048) and `TopologicalTorsion` (2048), preserving exact multiplicity shifts on large multi-ring scaffolds.
2. **$S_{\text{glob}}$:** Anchor-standardized RBF (`scale = 2*d_kept`) on normalized all-pair and heteroatom shortest-path histograms (`24` dims) plus global shortest-path and graph-Laplacian effective-resistance $R_{ij} = L^+_{ii} + L^+_{jj} - 2 L^+_{ij}$ moments (`16` dims).
3. **$S_{\text{ring-spec}}$:** Anchor-standardized RBF (`scale = 2*d_kept`) on **24 strictly cycle-intrinsic aromatic 6-ring topological & spectral invariants**:
   - For every non-fused aromatic 6-ring $C \subset G$, define its intrinsic **symmetry-breaking vertex set** purely from graph degree and atomic number:
     $$S(C) = \{v \in C : \deg_{\text{exo}}(v) > 0 \;\lor\; Z(v) \neq 6\},$$
     and classify $C$ as a **leaf/pendant ring** purely via ring-bridge topology ($\le 1$ exocyclic branch reaching another ring).
   - Cyclic arc distances $d_C(u, v) \in \{1, 2, 3\}$ are computed directly from the induced 6-ring adjacency matrix $A_C$ and $A_C^2$ (strictly independent of atom ordering!).
   - Ring-projected full-graph spectral physics between $u, v \in S(C)$: exact effective resistance $R_G(u, v)$, heat-kernel diffusion $H_t(u, v) = (e^{-t L})_{uv}$ at $t \in \{0.5, 1.5\}$, and Laplacian pseudoinverse entries $L^+_{uu}, L^+_{vv}, L^+_{uv}$. Because $u, v \in C$ are ring vertices, these form shared ring-vertex geometric observables across `methyl`, `methoxy`, `pyridyl`, and halogenated rings (while retaining substituent-dependent full-graph spectral contributions in $H_t$ and $L^+$).

**Explicit confirmatory scope & ring-free ablation:** Because $S_{\text{ring-spec}}$ explicitly computes cyclic arc distances on two-site pendant aromatic 6-rings (`ring_spec[0:6]`, computationally label-blind yet geometrically task-informed), passing the primary confirmatory gates (`T1`/`T2`) establishes **causal wording-blind transfer of explicitly computed general ring geometry into two frozen language models across zero-halogen scaffolds** (not unsupervised rediscovery of cyclic distance from scratch). To isolate how much transfer gain arises without any ring selector or explicit cyclic-distance histograms at all, `M2D-L19B` additionally runs a preregistered **ring-free diagnostic ablation (`dyn_post_only__topo_count_glob_live`)** using $K_{\text{count-glob}} = \frac{1}{3}(T_{\text{AP-cnt}} + T_{\text{TT-cnt}} + S_{\text{glob}})$ (which lifted calibration CV from `67.6%` to `83.4% ind / 95.1% paired` with zero ring features).

### 1.2 End-to-End Living Coupled-Oscillator Settlement (`dK/dt != 0`) vs Static Spectral Baseline (`dK/dt = 0`)
Both the living manifold (`topo_ring_live`) and matched end-to-end static spectral baseline (`topo_ring_static_e2e`) are constructed on the same `2,700` disjoint anchors (`K_NN = 25`, `DIM = 256`):
- **Living lattice (`CliffordMotherPrimitive + CLR`, `dK/dt != 0`):** Anchors settle on $S^{255}$ maximizing the inherited knob-free Coherence Capital proxy $C(Z) = I_\phi(Z)\sqrt{\mathrm{PR}(Z)}$ (`L-BFGS-B`, `40` steps against fixed `K_norm`), followed by inductive query insertion with alignment-coupled Bessel CLR edge plasticity $K_e \leftarrow K_e + \eta(c_e I_1(K_e)/I_0(K_e) - 2 K_e / k_{\text{nn}})$ (`CLR_STEPS = 8`, `CLR_ETA = 0.125`).
- **Static spectral baseline (`dK/dt = 0`):** Top-256 normalized coupling eigenvectors `Z0` row-normalized onto $S^{255}$, with zero-CLR (`CLR_STEPS = 0`) spherical query insertion.
- *(Interpretation note: the end-to-end living-minus-static contrast combines anchor coordinate settlement and query-time CLR edge plasticity rather than isolating CLR alone.)*

### 1.3 Phase 1 Calibration-Only 5-Fold CV Benchmark (Zero Peeking at `L18_BROADER` `test_pairs` or `L19_BROADER_FRESH`)
Evaluated strictly on `L18_BROADER` `anchors` (`2,700`) + `cal_pairs` (`900`, stratified 5-fold CV with strictly disjoint scaffolds, `LAM_DIFF = 0.05`):
- **Baseline `M2D-L18` `K_topo_general` (living CLR):** `69.44% ind / 83.56% paired` (`methyl 69.50%`, `methoxy 76.00%`, `pyridyl 62.83%`; Leave-One-Family-Out `LOFO = [65.8%, 74.8%, 56.2%]`).
- **Upgraded Zero-Knob `K_topo_ring_spectral` (living CLR):** **`99.11% ind / 100.00% paired`** (`methyl 99.67%/100%`, `methoxy 99.00%/100%`, `pyridyl 98.67%/100%`; **`LOFO = [99.7%, 98.7%, 97.7%]`**; `capital 5.8898 -> 6.4329`, `anchor_gram_rel_diff = 0.4221`, `cal_clr_motion = 0.1902`).
- **Generalization Control (`L8` Halogen, `4,095` refs + `960` cal pairs, zero halogen code):** **`97.97% ind / 100.00% paired`** (living CLR, `capital 6.8176 -> 7.2783`).
- **Atom-order permutation invariance:** `max_abs_diff <= 1.62e-12` across random SMILES renumberings.

---

## 2. Panels, Concrete Site-Neutral Wording, & 2x2 Attribution Design

### 2.1 Dual Zero-Halogen Panels
Both panels share the exact sealed `2,700` anchors and `900` `cal_pairs` from `L18_BROADER` (strictly disjoint from all test pairs):
1. **`L19_BROADER_FRESH` (PRIMARY CONFIRMATORY PANEL — `900` strictly unseen zero-halogen pairs, `100` per `(group, family)` cell across `methyl`, `methoxy`, `pyridyl` × `2-3, 2-4, 3-4`):** Deterministically mined from all 22 SHA-256 pinned PubChem shards (`hash domain = "M2D-L19B/broader_fresh/"`) with programmatic **100% exclusion** of all historical `L1..L16` AND all of `L18_BROADER` (`anchors`, `cal_pairs`, `test_pairs`, both `InChIKey-14` and carbon-skeleton Murcko scaffolds). Verified end-to-end by single-bond relocation, identical formula & exact mass `< 1e-9 Da`, zero halogens, **strict cross-family global motif uniqueness** (exactly one qualifying motif across the union `methyl ∪ methoxy ∪ pyridyl` and all positions `{2, 3, 4}`), and non-stereogenic attachment root. *(Diagnostic counts of cross-family secondary-motif pairs in the archived `L18_BROADER` calibration and test splits are also recorded in `lock.json`.)*
2. **`L18_BROADER` (EXPLORATORY APPLES-TO-APPLES REPLAY — `900` archived `M2D-L18` pairs):** Transparently labeled exploratory reuse of `L18_BROADER` enabling direct 2x2 molecular-vs-wording attribution on the identical molecules scored in `M2D-L18`.

### 2.2 Concrete Site-Neutral Calibration Wording (`new_wording`) vs `M2D-L18` Wording (`old_wording`)
- **`new_wording` (PRIMARY, zero `"benzene"`, zero `"halogen"`, zero `"orientation"`, zero lexical overlap with `s1..s8` & `example`, zero BPE drift on both `Qwen2.5-7B` and `OLMo-2-1124-7B`):**
  - Neutral prefix (`pb_len = 15` on both tokenizers): `"A six-membered aromatic ring has two key positions.\nRelative ring geometry:"`
  - Calibration prompts (`ortho (1,2)`, `meta (1,3)`, `para (1,4)`):
    `"A six-membered aromatic ring has its two key positions arranged in the {ortho (1,2)|meta (1,3)|para (1,4)} relationship.\nRelative ring geometry:"`
- **`old_wording` (`M2D-L18` control for exact 2x2 attribution):**
  - Neutral prefix: `"A substituted six-membered aromatic ring carries two functional sites.\nRelative ring geometry:"`
  - Calibration prompts: `"A substituted six-membered aromatic ring carries two functional sites in the {ortho|meta|para} orientation.\nRelative ring geometry:"`
- Both wordings use the **identical** 8 verified halogen-free `BROADER_GENERIC_ATLAS_CLAUSES` and **identical** 8 unfamiliar site-neutral test sentence sets `s1..s8` + `example` + `familiar` (`30` continuations). *(Note: `new_wording` is a bundled wording intervention changing the neutral prefix, calibration wording, explicit numerical `(1,2)/(1,3)/(1,4)` locants, and resulting calibration frames together; the 2×2 wording contrast measures this full bundle rather than numerical notation in isolation.)*

### 2.3 Arm Matrix (22 Molecular Arms per Model)
- **On `L19_BROADER_FRESH` (`16` molecular arms):**
  - `new_wording` unpatched + `oracle_3` (`colon_single`, `const_post_only_a0.75`, `dyn_post_only_a0.75`, `dyn_with_colon_a0.75`)
  - `dyn_post_only__topo_ring_live` (**PRIMARY**)
  - `dyn_post_only__topo_ring_live_swap` (contrast-conditioned label-swap inversion)
  - `dyn_post_only__topo_ring_live_shuf_0..3` (4 deterministic sign-flip shuffles)
  - `dyn_post_only__desc_15d` (15D RDKit global descriptor baseline)
  - `dyn_post_only__topo_ring_static_e2e` (end-to-end static spectral `dK/dt = 0`)
  - `dyn_post_only__topo_count_glob_live` (ring-free ablation: `K_topo_count_glob`, zero ring selector / cyclic-distance histograms)
  - `const_post_only__topo_ring_live` & `const_post_only__topo_ring_live_swap` (exact per-`(mol,tok)` float32 norm-matched constant post-colon direction, `max_norm_err <= 1e-5`)
  - `colon_single__topo_ring_live` (`alpha = 1.0` single-token colon baseline)
  - `dyn_with_colon__topo_ring_live` (diagnostic post-only vs with-colon comparison)
  - `dyn_post_only__topo_old_gen_live` (2x2 cell: `new_wording × old_kernel`)
  - `old_wording` unpatched + `oracle_3` (`dyn_post_only_a0.75`, `dyn_with_colon_a0.75`) + `old_wording__dyn_post_only__topo_old_gen_live` (2x2 cell: `old_wording × old_kernel`) + `old_wording__dyn_post_only__topo_ring_live` (2x2 cell: `old_wording × new_kernel`)
- **On `L18_BROADER` (`6` molecular arms, sharing `pre_cache`, `unpatched`, & `oracle_3`):**
  - `new_wording`: `dyn_post_only__topo_ring_live`, `dyn_post_only__topo_ring_live_swap`, `dyn_post_only__topo_ring_static_e2e`, `dyn_post_only__topo_old_gen_live`
  - `old_wording`: `old_wording__dyn_post_only__topo_old_gen_live`, `old_wording__dyn_post_only__topo_ring_live`

---

## 3. Preflight Parity & Runtime Provenance

1. **Exact `0.0` layer parity (`check_parity_for_layer`):** Verified before scoring on `cut21` (`Qwen2.5-7B`) and `cut24` (`OLMo-2-1124-7B`) for both `new_wording` and `old_wording` across `add_single`, `add_stream`, and `add_field`: all zero-error checks exact `0.0`, all active checks `> 0.0`.
2. **Zero gamma clipping:** `gamma_max = 4.0` safety bound with `total_capped == 0` enforced at runtime and verified in `analyze.py`.
3. **Exact per-`(mol,tok)` float32 norm matching:** `const_post_only` matches the exact realized per-`(mol,tok)` L2 norm of `dyn_post_only` within `<= 1e-5`.
4. **Verified execution provenance:** `prepare.py` seals SHA-256 digests of all M2D-L19B scripts and imported scientific dependencies into `lock.json` (`code_sha256`). `run_gpu.py` always verifies checked-out Git `HEAD` and cleanliness when Git is available (`provenance_mode = "verified_git_clean"`), rejects any `--execution-commit` mismatch against `HEAD` or `lock["commit"]`, and verifies runtime file digests against `lock["code_sha256"]` (in exported non-Git execution, requires exact commit match and sealed runtime digest verification, recording `provenance_mode = "exported_bundle_sha_verified"`).

---

## 4. Preregistered Two-Tier Verdict & Decision Gates (Exact 1-to-1 Match with `analyze.py`)

All 95% CIs use whole-pair stratified bootstrap (`N_BOOT = 9999`, 9 `(group, family)` strata, `alpha = 0.05`) with deterministic seeds `SEED = 20261224` (`l19_fresh`) and `SEED + 1` (`l18_broader`). Primary gates evaluate `prior_cal` (`score - unpatched`) on `full_mean_lp` pooled across `s1..s8` on the strictly fresh confirmatory panel **`L19_BROADER_FRESH`** (`dyn_post_only__topo_ring_live`, `alpha = 0.75`).

| Gate | Model / Tier | Required Checks (ALL must hold for PASS) |
|---|---|---|
| **`T1_Qwen`** | `Qwen2.5-7B cut21` · **Tier 1: Causal Signal Confirmed** (`9` checks) | `ind_ci[0] > 0.52`, `ass_ci[0] > 0.54`, `same_choice < 0.80`, `label_swap_ind < 0.48`, `(live - label_swap)_ind_ci[0] > 0.05`, `(live - mean_shuf)_ind_ci[0] > 0.0`, `(live - desc_15d)_ind_ci[0] > 0.0`, all 3 families (`methyl`, `methoxy`, `pyridyl`) `ind > 0.50`, breadth `>= 3/8` sets (`ind > 0.52` AND `label_swap_ind < 0.48`) |
| **`T1_OLMo2`** | `OLMo-2-7B cut24` · **Tier 1: Causal Signal Confirmed** (`9` checks) | Identical 9 checks on `OLMo-2-7B cut24` |
| **`T2_Qwen`** | `Qwen2.5-7B cut21` · **Tier 2: Full Mastery Cleared** (`14` checks) | `ind_ci[0] > 0.56`, `ass_ci[0] > 0.60`, all 3 contrasts `ind > 0.50`, `same_choice < 0.75`, `label_swap_ind < 0.45`, `label_swap_ass < 0.45`, `(live - label_swap)_ind_ci[0] > 0.10`, `live > max_shuf` (ind & ass), `(live - mean_shuf)_ind_ci[0] > 0.0`, `(live - desc_15d)_ind_ci[0] > 0.0`, `(live - colon_single)_ind_ci[0] > 0.04`, breadth `>= 5/8` sets (`ind > 0.55` AND `label_swap_ind < 0.45`), all 3 families (`methyl`, `methoxy`, `pyridyl`) `ind > 0.54` |
| **`T2_OLMo2`** | `OLMo-2-7B cut24` · **Tier 2: Full Mastery Cleared** (`14` checks) | Identical 14 checks on `OLMo-2-7B cut24` |
| **`R1_Qwen`** | `Qwen2.5-7B cut21` · **Norm-Matched Dynamic Routing** (`4` checks) | `dyn_post_only_ind_ci[0] > 0.52`, `dyn_post_only_swap_ind < 0.48`, `(dyn_post_only - const_post_only)_ind_ci[0] > 0.0`, `(dyn_post_only - const_post_only)_ass_ci[0] > 0.0` |
| **`R2_OLMo2`** | `OLMo-2-7B cut24` · **Norm-Matched Dynamic Routing** (`4` checks) | Identical 4 checks on `OLMo-2-7B cut24` |

### Overall Two-Tier Verdict Rule
- **`TIER_2_FULL_MASTERY_BOTH`:** `T2_Qwen` AND `T2_OLMo2` both PASS.
- **`TIER_2_SINGLE_MODEL_PLUS_TIER_1_BOTH`:** `(T2_Qwen or T2_OLMo2)` AND `(T1_Qwen and T1_OLMo2)` PASS.
- **`TIER_1_CAUSAL_SIGNAL_BOTH`:** `T1_Qwen` AND `T1_OLMo2` both PASS (not yet Tier 2).
- **`PARTIAL_SINGLE_MODEL`:** Exactly one of `T1_Qwen`, `T1_OLMo2` passes.
- **`NULL_NO_CAUSAL_SIGNAL`:** Neither passes Tier 1.

**Explicit Non-Gating Attribution & Diagnostics:** Complete 2x2 molecular-kernel (`K_topo_ring_spectral` vs `K_topo_general`) × wording-calibration (`new_wording` vs `old_wording`) paired-bootstrap attribution tables on both `L19_BROADER_FRESH` and exploratory `L18_BROADER` (pure molecular gain, pure wording gain, total gain, interaction synergy — pooled, by family, and by contrast using restricted normalized whole-pair bootstrap weights); ring-free ablation contrasts (`ring_spec - count_glob` and `count_glob - old_gen` on `L19_BROADER_FRESH`); end-to-end living (`dK/dt != 0`) vs static spectral (`dK/dt = 0`) paired diffs; `dyn_post_only` vs `dyn_with_colon` paired diffs; `new_wording` vs `old_wording` `oracle_3` summaries; and secondary `full_sum_lp`.
