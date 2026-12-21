# M3D-23 (`ring3d01`) — Preregistration Protocol: Unified Resolvent Normal-Bundle Transport, Cross-Motif Ring Steering & Balanced Chiral Parity

- **Study ID:** `M3D-23` (`ring3d01`)
- **Evidence Tier:** `HYPOTHESIS` (empirical outcomes ceiling: `PRELIMINARY / EXPLORATORY`; `PROVEN (Lean 4)` applies strictly to the `15/15` closed-form theorems in `lean/NormalBundleTransport.lean` and the `9/9` closed-form theorems in `lean/Stereo3DSpectral.lean`)
- **Formal Companion:**
  - `experiments/molecular_3d_reconstructed/lean/NormalBundleTransport.lean` (`15/15` theorems, `0 sorry`, `0` warnings under `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only; SHA-256 `cfc89920d8caac99e84f94e4681ac5dbddadb2fa3dc4fd2bca0a59e12778441a`)
  - `experiments/molecular_3d_reconstructed/lean/Stereo3DSpectral.lean` (`9/9` theorems, `0 sorry`, standard axioms only; SHA-256 `444f0d58a43b0c6eace340c26bef6e55021ab4bfa5bc28ca60c54e0b1ecd0b75`)
- **Input & Source Manifests:** `experiments/molecular_3d_reconstructed/ring3d_sources.json` (`f0cf4cf81ff1ba4f258744f2fe28f374f546fe7107aa3533ee1d7bce38222f35`) and `experiments/molecular_3d_reconstructed/ring3d_inputs.sha256` (locked in Commit 1)
- **Stage-1 Co-Design:** Independent Astra Stage-1 Co-Design (`PROCEED WITH CORRECTIONS`; all 6 sections integrated verbatim prior to locking Commit 1)
- **Frozen Recipients (Matched 75% Depth, BF16, `sdpa`, Exact `batch_size = 60`):**
  1. `Qwen/Qwen2.5-7B` (`d149729398750b98c0af14eb82c78cfe92750796`, 28 layers, `d = 3584`, `cut21`)
  2. `allenai/OLMo-2-1124-7B` (`7df9a82518afdecae4e8c026b27adccc8c1f0032`, 32 layers, `d = 4096`, `cut24`)

---

## 1. Central Scientific Hypothesis & Three-Rung Cross-Motif Transfer Ladder

M3D-22 (`stereo3d01`) established strong within-motif 3D alkene geometry and wording-blind causal steering (`G1`, `G3`, `G6` passed) while honestly falsifying zero-recalibration cross-motif transfer from acyclic alkenes (`Cohort A`) to saturated rings (`Cohort B`, `G5` failed) and exposing a tokenizer-skewed chiral text oracle (`' clockwise'` = 1 token vs `' counterclockwise'` = 4 tokens in both 7B models).

M3D-23 (`ring3d01`) cleanly decouples and tests **both** failure mechanisms on **25 completely untouched PubChem shards (`shard_069..093`)**, using **zero neural networks, zero Cohort B labels, and zero stereochemistry flags inside any feature extractor**:

### Three-Rung Pure-Physics Cross-Motif Transfer Ladder (`Alkene A -> Saturated Ring B`)

1. **Rung 1 — Global Reflection-Even 3D Baselines (`global_*`):**
   Exact M3D-22 reflection-even 3D channels (`R3D_EffRes`, `Spec3D_BurgHeat`, `Shape3D_Fold`) evaluated via `global_burg_even3`, `global_cc_phalf_even3`, `global_direct_even3` (primary Rung-1 comparator), `global_direct_even3_unlabeled_align`, `global_direct_all5_legacy`, `Rg_only`, `R3_shell3_only`, `blind_2d_topo`, and `desc_15d`.
2. **Rung 2 — Core-Agnostic 3D-vs-2D Spectral & Metric Distortion (`metric_ratio_3d2d`, 86 features):**
   Uses **only** full-molecule 3D heavy-atom coordinates and the unweighted stereo-stripped 2D bond graph (zero ring membership, double-bond identification, or attachment selection):
   - Dimensionless covalent bond length $\ell = \frac{1}{|E|}\sum_{(i,j)\in E} d^{(3D)}_{ij}$,
   - Gaussian 3D Laplacians $W_{3D}(\sigma)$ at $\sigma / \ell \in \{1.5, 2.5, 4.0\}$,
   - Mean-eigenvalue normalized Laplacians $\widetilde L = \frac{n-1}{\operatorname{Tr} L} L$ (fixing average nonzero eigenvalue to $1$ across both 2D and 3D graphs),
   - 2D shortest-path shell statistics (`d_2D ∈ {2, 3, 4, >=5}`: mean, std, min, max) of $d_{3D}/(\ell d_{2D})$ (`16` features) and $R_{3D}/R_{2D}$ (`48` features),
   - Heat and resolvent trace excesses $\Delta H(\beta)$ and $\Delta R(\gamma)$ at $\{0.2, 0.5, 1.5\}$ (`18` features), plus `4` shell-presence indicators (`86` total).
   - **Confirmatory evaluation (`G1`) is strictly RAW** (zero Cohort B exposure). A secondary diagnostic (`metric_ratio_3d2d_unlabeled_align`) applies exact mean-only unlabeled Cohort B anchor translation $x'_B = x_B - \bar x_{B,\mathrm{anchor}} + \bar x_{A,\mathrm{anchor}}$, which by `NormalBundleTransport.lean` Theorem 15 (`fixed_readout_translation_pair_invariant`) is an **`ALGEBRAIC IDENTITY`** preserving raw within-pair score differences identically ($\le 10^{-12}$).
3. **Rung 3 — Unified Resolvent Normal-Bundle Transport (`normal_bundle_resolvent`, Centerpiece — Lean 4 Proven):**
   Operates strictly on an immutable `StereoBlindGraph` (zero stereo tags, zero CIP calls, zero motif labels):
   - Enumerates all eligible stereo-blind rigid 2D cores: acyclic disubstituted `CH=CH` edges and chordless nonaromatic single-bonded 5/6-rings with eligible carbon attachments (`Z=6`, `1 H`, `ring_edge_deg == 2`, belonging to exactly `1` chordless cycle, `1` external heavy neighbor).
   - Evaluates **ONE smooth analytic $3\times 3$ resolvent equation** (`p = 2`, $\tau = 0.02\text{ \AA}^2$) identically on both 1D alkene cores and 2D puckered ring cores:
     $$\Sigma_S = \frac{1}{|S|}\sum_{i\in S}(r_i - \bar r)(r_i - \bar r)^\top, \qquad b_u = (\Sigma_S + \tau I)^{-1}\hat e_u, \qquad b_v = (\Sigma_S + \tau I)^{-1}\hat e_v,$$
     $$\kappa_\perp = \frac{b_u^\top b_v}{\|b_u\|\|b_v\|}, \qquad x = -\kappa_\perp \quad (\text{trans / E} = +1,\; \text{cis / Z} = -1).$$
   - Equal-weight averaging across ALL eligible tuples (zero cherry-picking) and across $K=4$ converged conformers.
   - Archived BOTH uncalibrated (`normal_bundle_uncalibrated`) AND via Cohort A-fitted zero-intercept scalar ridge ($w > 0$ required, `c_rms` from `A_cal` only), alongside a conventional two-formula local comparator (`local_plane_angle_baseline`) and `normal_bundle_sign_only`.

---

## 2. Untouched PubChem Shards, Complete Exclusions & Cremer–Pople-Free Cohorts

### 2.1 Complete Exclusion Universe
1. All `M2D-L1..L9` (`125,652` keys + `78,068` scaffolds), `M2D-L16`, and `M3D-01..M3D-21` keys, standardized parents, flat SMILES, and multiring Murcko scaffolds (matching pinned `stereo3d01/exclusion_universe.json.gz`).
2. Development shards `shard_001..003, shard_043` (`4,000,000` rows), verifying M3D-22's exact `4,292,903`-key union (`4d2417ee...`) PLUS strengthened unconditional raw-SMILES connectivity extraction.
3. **ALL `4,700` M3D-22 retained molecules** (`A_anchor=2400, A_cal=200, A_test=300, B_test=180, C_anchor=1200, C_cal=180, C_test=240`), recovered and verified bit-for-bit against all `21/21` split SHA-256 seals in `stereo3d01/cohort_lock.json`, archived in `results/molecular_3d_reconstructed/ring3d01/m3d22_retained_4700.json.gz`, and excluded by `ik14`, `std_ik14`, `flat_smi`, and `multiring` Murcko scaffold.
4. All `25` M3D-22 scanned shards (`shard_044..068`) are excluded by partition; M3D-23 scans **ONLY** untouched **`shard_069.parquet` through `shard_093.parquet`** (`25` shards, pinned in `ring3d_sources.json`), enforcing full exclusion pre-stopping (`post_scan_excl == {}`).

### 2.2 Critical Conformer Inclusion Fix (Zero Circularity)
- **ALL Cremer–Pople mean-plane projection rejection rules (`< 0.15` or parity disagreement) are REMOVED from Cohort B conformer inclusion** so conformer filtering cannot circularly favor `normal_bundle_resolvent`.
- Cohort B conformers (`K = 4`, `ETKDGv3` + converged `MMFF94`, `maxIters = 300`, stereo-independent deterministic seeds) are accepted strictly by independent topological ring parity preserved after 3D optimization (`AssignStereochemistryFrom3D` + `ring_topological_cis_trans`).
- Cremer–Pople projections and `NormalBundleTransport.lean` Theorem 13 sufficient-condition margins are computed **strictly POST-inclusion** as diagnostic subgroups (`low_cremer_pople_lt_015`, `high_cremer_pople_ge_015`, `lean_thm13_suff_gt_0`, `lean_thm13_suff_le_0`).

### 2.3 Nine Mutually Disjoint Splits & Full Identity Manifests
All 9 splits are jointly disjoint under exact `ik14`, `std_ik14`, `flat_smi`, nonempty multiring Murcko scaffold, and stereo-blind `ECFP4 < 0.40` (`0` cross-split structural components), with **FULL identity manifests for ALL 9 splits** (including all anchors) saved in `cohort_lock.json`:
- **Cohort A (`Alkene E/Z`):** `A_anchor = 1,024` (`512 E + 512 Z`, zero Cohort B motifs), `A_cal = 160` singleton pairs (zero Cohort B motifs, `n_tuples == 1`), `A_test = 240` pairs (`+ 60`-pair independent-seed sensitivity `A_test_indep`).
- **Cohort B (`Saturated 5/6-Ring cis/trans`, ZERO Cohort B Calibration):**
  - `B_anchor_unlabeled = 200` singletons (`40/cell`, strictly label-blind — never label-balanced or label-conditioned; post-hoc cis/trans ratio logged transparently).
  - `B_test_single = 250` singleton-component pairs (`50/cell` exact equal across all 5 `(ring_size, ring_dist)` cells; deterministic equal-cell fallback `50 -> 40 -> 30`; `n_tuples == 1`; includes both chiral rings and symmetric 1,4-cyclohexanes; reports `pure_single_core`, `spectator_core`, `carbocycle`, and `heterocycle` breakdowns separately).
  - `B_test_distractor <= 50` multi-core challenge pairs (`n_tuples >= 2`, differing on exactly 1 ring tuple while all other tuples & stereocenters stay fixed; reports BOTH blind equal-average AND explicitly `addressed_tuple` diagnostics).
- **Cohort C (`Chiral R/S`):** `C_anchor = 512` (`256 R + 256 S`), `C_cal = 128` pairs, `C_test = 200` pairs (both exact mirror-reflected AND independently generated `ETKDGv3` + `MMFF94` conformers).

---

## 3. Molecule-Blind Dual-7B Text Oracle Pre-Validation & Locked Prompt Suite

Prior to locking Commit 1 (with ZERO molecular data, ZERO steering vectors, and ZERO hidden-state patching), two sequential molecule-blind dual-7B text oracle screens (`ring3d_oracle_screen.py` & `ring3d_oracle_screen_v2.py`, exact equal pos/neg continuation token lengths in BOTH tokenizers, `0` BPE drift, `div_k >= 2` for `RING`, `0` word 2/3-gram overlap with `GENERIC_RING_CLAUSES`) were executed on BOTH `Qwen/Qwen2.5-7B` and `allenai/OLMo-2-1124-7B` under bilateral per-clause floors ($m_+ \ge +0.010, m_- \le -0.010$ full & suffix; $m_+ \ge +0.050, m_- \le -0.050$ fdiv) and archived permanently:
- **Round 1 Receipt:** `results/molecular_3d_reconstructed/ring3d01/oracle_screen_receipt.json` (SHA-256: `86f442f42b20fad4a7926a11e94be4a176baef45d761c1e64d8335330728d8c7`)
- **Round 2 Receipt:** `results/molecular_3d_reconstructed/ring3d01/oracle_screen_v2_receipt.json` (SHA-256: `dbde2ac38219c05113ee0e0fa892a304112d0ac7c53c4e1b7a595ce27046a726`)
- **Locked Prompt Module:** `experiments/molecular_3d_reconstructed/ring3d_prompts.py`

Exact outcome-blind pre-validation results across all four prompt families:
- **Shared Cross-Motif Suite (`shared_stem_4`, `sh1..sh6`, `div_k = [7, 10, 12, 10, 5, 6]`, `branch_single` for `G3`):** **`6/6` STRICT JOINT BILATERAL PASS** in BOTH `Qwen2.5-7B` and `OLMo-2-1124-7B` (Round 1; `fdiv` margins up to `+2.62 / -2.87` Qwen, `+2.43 / -2.41` OLMo-2).
- **Ring-Specific Wording-Blind Suite (`ring_v2_stem_2`, `rg1..rg8` = `rg1#1, rg2#1, rg3#0, rg4#1, rg5#0, rg6#2, rg7#2, rg8#2`, `div_k = 10..14`, `dyn_post` / `const_post` / `dyn_with_colon` / `const_with_colon` / `dyn_post_prefix_only` / `branch_single` for `G4`, using 8-clause ring-specific `GENERIC_RING_CLAUSES`):** **`8/8` strong antisymmetric `trans - cis` oracle separation** in BOTH models (`fdiv` contrast `+0.56` to `+1.75` nats in Qwen, `+0.77` to `+2.64` nats in OLMo-2). Transparently disclosed: under the strict neutral-centered bilateral split, `OLMo-2` passed `7/8` slots while `Qwen` passed `3/8` (`6/8` on `full` margin) because the neutral stem carries a slight baseline `cis` prior on Qwen (which cancels out under antisymmetric steering `0.5*(h_trans - h_cis)` and prior-subtracted margin `M(a) - M(0)`).
- **HONEST OUTCOME-BLIND DUAL-7B ORACLE-DEVELOPMENT FAILURE — Chiral (`chiral_v2_stem_1`, `ch1..ch6`) & Reversed-View (`chiral_rev_v2_stem_1`, `ch_rev1..ch_rev4`):** Across all `8` predeclared chiral stems and `6` reversed-view stems (including explicit Cahn–Ingold–Prelog wording and exact balanced token lengths), `allenai/OLMo-2-1124-7B` passed `0/6` slots on `chiral_v2_stem_1` (max `2/6` on any stem), and NEITHER model passed any reversed-view slot (`0/4` in both!). Meanwhile, `Qwen/Qwen2.5-7B` passed `4/6` strict bilateral slots (`6/6` bilateral `full` margin) on `chiral_v2_stem_1`. Per Astra Stage-1 Co-Design Sec. 3, **we do NOT relax bilateral thresholds and do NOT add unlogged screening rounds**: dual-7B chiral text steering is recorded honestly as a pre-Commit-1 oracle-development failure, **Gate `G5`** tests pure-physics 3D chiral generalization on independently generated `C_test_ind` conformers + exact mirror controls, and `ch1..ch6` (`chiral_v2_stem_1`) + `ch_rev1..ch_rev4` (`chiral_rev_v2_stem_1`) are archived in BOTH models strictly as a **prespecified secondary diagnostic ledger** (testing the causal contrast between Qwen's `4/6` valid oracle and OLMo-2's `0/6` absent oracle).

---

## 4. Living Lattice (`dK/dt ≠ 0`) Channel-Selection Transfer (`G6`)

On the 5-channel M3D-23 kernel library `[Blind_2D, Global_Spec3D, Metric3D_2D_Ratio, NormalBundle_Resolvent, Chiral3D_Clifford]` standardized strictly on `A_anchor`, the living richness-regularized CLR cavity starts at uniform $p_0 = (1/5, \dots, 1/5)$ and ascends grouped deleted-component PRESS + sample-scaled Burg richness **using Cohort A calibration (`A_cal`) ONLY** ($T = 128$, dual coarse `256` + refined `512` step-doubling certification: simplex err $\le 10^{-12}$, `refine_dx_inf <= 1e-4`, `refine_dE <= 1e-7`):
- **3 Confirmatory Controls (living must achieve strictly lower held-out MSE than ALL 3 on BOTH `A_test` AND `B_test_single`):** `static_unif_all5`, `static_gamma_matched`, and `shadow_initial_gradient`.
- **5 Secondary Comparators (archived alongside):** `shadow_predictive_gradient` (frozen predictive gradient at $t=0$ with live Burg richness gradient), `normal_only`, `static_unif_even3_new`, `living_shuffled_cal`, and `permuted_final_weights`.

---

## 5. Six Confirmatory Gates (`G1–G6`, Holm-6 at $\alpha = 0.05$) & Statistical Policy

- **Bounded accuracies (`I_g, P_g ∈ [0, 1]`) on `G` independent equal-weight structural components:** Exact finite-sample one-sided **Bernoulli-KL (Chernoff / Hoeffding) upper tail bound** $p = \exp(-G \cdot D_{\mathrm{KL}}(\bar X \,\|\, m))$ when $\bar X > m$ (eliminating artificial $p = 0$ saturation when empirical accuracy hits `100%`).
- **Continuous differences / reversal gains / first-divergent-token effects / MSE reductions:** One-sided **null-centered matched structural-component bootstrap** (`9,999` resamples, stratified by `(ring_size, ring_dist)` cell on `B_test_single`, exact plus-one correction).
- **Calibration correspondence:** `9,999` component-blocked Rademacher sign flips of `A_cal` (`G1`, `G2`) and `C_cal` (`G5`), exact plus-one correction.
- Within each gate, $p_{\mathrm{raw}} = \max(\text{all required component } p\text{-values})$ if all deterministic guards pass, else $1.0$; then Holm-Bonferroni step-down across `G1–G6` at $\alpha = 0.05$.

| Gate | Claim | Primary Arm & Cohort | Required Conditions (ALL must hold for PASS) |
|---|---|---|---|
| **G1** | Core-agnostic 3D-vs-2D metric distortion transfers raw `A -> B` | Raw `metric_ratio_3d2d` on `B_test_single` (zero B exposure) | `I > 0.55`, `P > 0.60` (Bernoulli-KL), paired `I - I(global_direct_even3) > 0` (null-centered boot), `A_cal` perm `p`, `Blind_2D` exact `0.0` |
| **G2** | **Centerpiece:** Unified normal-bundle resolvent solves `A` & zero-recal `B` | `normal_bundle_resolvent` on `A_test` & `B_test_single` | `A_test`: `I > 0.90, P > 0.90`; `B_test_single`: `I > 0.80, P > 0.85`, paired `I - I(global_direct_even3) > +0.10`, `A_cal` perm `p`; `slope > 0`, `Blind_2D` exact `0.0` |
| **G3** | Cross-motif shared steering via `normal_bundle_resolvent` | `sh1..6` (`branch_single`) on BOTH `A_test` & `B_test_single`, BOTH Qwen & OLMo-2 | All 4 `(model, cohort)` cells: `I > 0.55`, `P > 0.60`, `R > 0.10`, `F > 0`, breadth `>= 4/6` |
| **G4** | Ring-specific wording-blind `dyn_post` steering on `B_test_single` | `rg1..8` (`dyn_post`, `t >= colon+1`, fallback `<= 5%`), BOTH Qwen & OLMo-2 | Both models: `I > 0.55`, `P > 0.60`, `R > 0.10`, `F > 0`, breadth `>= 5/8` (`dyn_post - const_post > 0.02` reported as prespecified secondary contrast) |
| **G5** | Chiral Clifford molecular generalization (`C_test_ind`) & exact mirror controls | `chiral_direct_clifford` on `C_test_ind` + mirror parity controls | Mol `C_test_ind`: `I > 0.85, P > 0.85` (Bernoulli-KL), `C_cal` perm `p`; exact mirror controls `<= 1e-12` across all 7 reflection-even channels + exact Clifford oddness `<= 1e-12` (dual-7B `ch1..6` & `ch_rev1..4` steering archived as secondary diagnostic after honest OLMo-2 `0/6` pre-Commit-1 oracle failure) |
| **G6** | Living richness CLR channel-selection transfer (`A_cal` only) | `living_richness_all5` held-out MSE on BOTH `A_test` & `B_test_single` | Strictly lower MSE vs `static_unif_all5`, `static_gamma_matched`, and `shadow_initial_gradient` on BOTH `A_test` AND `B_test_single`; dual certified trajectories |

### Hard Invalidation Conditions (Invalidate Affected Claim Only)
1. Any connectivity, standardized-parent, multiring Murcko, or `ECFP4 >= 0.40` leak across any of the 9 splits or against the complete exclusion universe (including all 4,700 M3D-22 retained molecules).
2. Nonzero `Blind_2D` pair difference (`> 1e-12`), violated exact mirror parity (`> 1e-12`) or chiral oddness (`> 1e-12`) on `C_test_mir`, or violated paired-ranking invariance (`> 1e-12`) under unlabeled anchor translation.
3. Any test-dependent centering, score scaling, Cohort B label usage in `A -> B` arms, or outcome-driven exclusion.
4. Ring `dyn_post` cancellation fallback `> 5%`, uncertified or non-conserving living/shadow ODE trajectory, failed `0.0` GPU preflight parity, or duplicate-row tile spread `> 1e-6`.
