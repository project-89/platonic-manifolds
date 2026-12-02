# Platonic Manifolds (`project-89/platonic-manifolds`)

**Zero-neural-network spectral-nematic representation geometry, rigid Platonic alignment, and $E(3)$-invariant physical domain manifolds.**

> **Core Ethos:** *No hype, all physics, math, and geometry.* Pretrained neural models trained by backpropagation converge onto a shared relational subspace (up to orthogonal rotation) because gradient descent approximates a pre-existing convex spherical equilibrium of the underlying coupling operator. Here we provide the reusable pure-math **`zero_nn`** library, plug-in physical domain encoders (starting with fail-closed world graphs and $E(3)$-invariant 3D molecular electron density), reproducible benchmarks, focused preprints, and verbatim independent Claude Opus adversarial audits.

> **Program Status & Roadmap (`2026-12-01`):** See [`STATUS_AND_NEXT.md`](STATUS_AND_NEXT.md) for the complete standalone workspace status, pure geometric intelligence transfer assessment, and ordered roadmap (**Paper 6 `v1.2.0`** Opus 5.5 R3 `PASS`, **`EXP-NEXT-17` `8/9` Holm-3 PASS + `1` honest null `H3c`** Fable R3 Pre-Run + Opus R2 Post-Run `PASS`, next: Lean 4 Cross-Company Cancellation, Reflexive `C5` Self-Monitoring, & Continuous Lie-Group Sectors). All `12` experiment suites (`98` scripts, `18` pre-registrations) are unified under [`experiments/`](experiments/README.md).

---

## 2-Second CPU Quickstart (`pip install -e .`, NumPy + SciPy Only)

```bash
pip install -e .
python papers/01_zero_nn_platonic_manifold/reproduce.py
pytest -q
```

Verify in `< 2 s` on any laptop CPU:
- **InfoNCE ≡ Nematic Lohe algebraic identity** (`|err| ≤ 2.2e-16`; Lean 4 verified in `project-89/Foundation`).
- **Sub-millisecond zero-anchor-drift online insertion** (`0.02 ms` Nyström / `0.60 ms` Frozen-Bath Lohe, `0.0` anchor drift, `cos = 0.9998` global basin uniqueness).
- **Strictly causal prefix nematic anti-collapse** (`0.0e+00` future leakage in FP64/FP32; `6.9% → 90.8%` zero-NN depth-16 MQAR).
- **Rigid orthogonal Procrustes $R \in O(d)$ recovery** (`cos > 0.999999`).

---

## Reusable `zero_nn` Library API

Designed to be imported cleanly by sibling repos (`project-89/lohecore`, `project-89/coherence-compression`, `project-89/Foundation`) and external researchers:

```python
from zero_nn import (
    build_sym_knn_coupling,
    solve_nematic_lohe,
    solve_burg_logdet_lohe,
    adiabatic_burg_step,
    insert_online_burg_lohe,
    solve_tikhonov_resolvent,
    solve_tikhonov_heat_kernel,
    solve_directed_bipartite_product_sphere,
    water_filling_diagnostics,
    solve_nystrom,
    insert_online_nystrom,
    insert_online_frozen_bath,
    causal_prefix_nematic_force,
    causal_sherman_morrison_resolvent_force,
    causal_sherman_morrison_rollout,
    solve_coherence_capital_lohe,
    insert_online_coherence_capital,
    solve_sparse_coherence_capital,
    solve_sparse_directed_coherence_capital,
    insert_online_sparse_directed_coherence_capital,
    embed_sentence_coherence_capital,
    fit_procrustes_orthogonal,
    fit_abelian_torus_u1,
    fit_commuting_signed_orthogonal,
    fit_trigram_gauge_operators,
    transport_sentence_bidirectional_gauge,
    relax_spherical_nematic_batch,
    fold_sequence_with_r_super,
    build_centered_semantic_atlas,
    rollout_causal_semantic_base,
    compute_exact_train_4gram_discounts,
    fit_mkn3_eval_tables,
    fit_mkn4_eval_tables,
    build_exact_mkn_prob_batch,
    score_gibbs_fiber_bundle_cpu64,
    spectral_fiber_dimensions,
    truncate_atlas_subspace,
    rollout_continuous_curve_with_pivots,
    fit_true_recursive_mkn4_eval_tables,
    build_true_recursive_mkn4_prob_batch,
    fit_base_sector_operators_single_stage,
    build_sparse_article_cache_rows,
    block_diag_orthogonal,
    fit_symmetric_mahalanobis_whitener,
    symmetric_mahalanobis_cosine,
    fit_affine_domain_reflections,
    route_and_apply_affine_reflection,
    contrastive_basin_energy,
    contrastive_spherical_relaxation,
    build_trace_coherence_capital_manifold,
    o_d_invariant_gram_distance,
    fit_sector_step_procrustes_bank,
    fit_abelian_step_bank,
    fit_ridge_step_bank,
    rollout_associative_step_chain,
    competing_basin_contrastive_relax,
    eval_context_anchored_negation_reflection,
    select_d_optimal_prompt_subset,
    discover_unsupervised_transition_fiber,
    filter_transitions_by_self_consistency,
    fit_self_consistent_precision_weights,
    select_precision_weighted_fisher_subset,
    polar_procrustes_denoising_margin,
    gauge_gram,
    gauge_curvature,
    normalized_gauge_capital,
    direct_sum_density,
    unified_space_gauge_observables,
    gauge_spherical_grad,
    unified_spherical_grads,
    solve_unified_metriplectic_ascent,
    self_dual_su2_4,
    anti_self_dual_su2_4,
    hodge_dual_so4,
    chirality_index_so4,
    riemannian_hessian_su2_crystal,
    discover_gauge_operators_from_stream,
    apply_subspace_factored_gauge_fold,
    estimate_algebraic_equivariance_precision,
    filter_transitions_by_equivariance,
    score_donor_sector_coherence,
    harvest_multimodel_geometric_bundle,
    discover_prose_gauge_operators,
    rollout_prose_subspace_fold,
    select_multimodel_precision_fisher_schedule,
    harvest_soft_gated_multimodel_bundle,
    embed_o_to_so_ambient,
    embed_vec_to_ambient_sphere,
    build_train_whitened_timecell_keys,
    apply_angular_cue_noise,
    physical_c0_candidate_wta_decision,
    fit_analytical_organ4_mouth,
    speak_organ4_50k_mouth,
    physical_c0_internal_cleanup,
    mouth_full_vocab_distribution_batch,
    calibrate_c1_ruler,
    calibrate_c3_prime_curvature_ruler,
    run_c1_shape_battery,
    run_c2_looping_battery,
    run_c3a_fisher_holonomy_battery,
    run_c3b_gauge_holonomy_and_closure,
    run_c4_poise_battery,
    run_c5_self_access_battery,
    LivingPlatonicManifold,
    select_max_surprise_subset,
    ratio_margin_score,
    fit_rigid_procrustes,
    verify_infonce_nematic_identity,
)
```

Optional domain extras: `pip install -e ".[mouth]"` (`tokenizers`), `.[chem]` (`RDKit`, `scikit-learn`), `.[dft]` (`PySCF`), `.[llm]` (`torch`, `transformers`).

---

## Research Papers Inside This Program (`papers/`)

| Paper | Folder | Evidence Tier | Headline Result |
|---|---|---|---|
| **Paper 0 — *The Platonic Rotation*** | [`papers/00_platonic_rotation/`](papers/00_platonic_rotation/README.md) | `MEASURED` | Constructive orthogonal rotation aligns `gemini-embedding-001` ↔ `text-embedding-3-large` at **`99.3%` held-out top-1** across 10 domains (`D* ≈ 109`, 7 embedders, Platonic Centroid Score). |
| **Paper 1 — *The Analytical Shape of Shared Representations* (`v2.1.0`, Zero-NN Static Core)** | [`papers/01_zero_nn_platonic_manifold/`](papers/01_zero_nn_platonic_manifold/MANUSCRIPT.md) | `PROVEN (Lean 4)` + `MEASURED (Opus + Fable R4 PASS)` | Tight `~5,620`-word pure-geometry core (`0.02 s` CPU reproducer, 3 figures, zero chemistry): InfoNCE 2nd-order `≡` Nematic Lohe (`|err| ≤ 2.2e-16`), Spectral Lohe–Nyström–Fiedler unification & full-rank cures, 5-LLM Pareto plateau (`66.55%–68.61%`), live 5-LLM fail-closed `E6 v4` steering (`24.61%` vs `2.92%`, `5/5` LLMs), `E7b` $O(d)$ symmetry breaking, and §6 Transformer geometry implications. |
| **Paper 2 — *Do $E(3)$-Invariant 3D Spectra Beat 2D Graphs on Novel Scaffolds?*** | [`papers/02_3d_molecular_resonance/`](papers/02_3d_molecular_resonance/PAPER_DRAFT.md) | `MEASURED (Opus 5.5 + Fable 5.2 Audited E7c + R3D v1.1 + v2 + v3 + v3.2)` | Pure 2D graphs steer 5 live LLMs (`E7c`: `34.68%` vs. `2.03%`, `p ≤ 0.0002`). Scaled `R3D v1.1` (`N = 1,011`, `27` classes, `469` clusters, `20 × 5` CV, DFT `4/5` gates `r = 0.966–0.999`): `4/10` Holm PASS (`H2a/b/c`, `H7`); `H6`/`H8` fusion lift not supported. Pre-registered **`R3D v2`** (`MolecularFieldGeometry.lean`, `50` Lean thms): `2/8` Holm PASS (`V2-H2` `+8.01 pp` paired with adverse `3D < 2D` `-4.85 pp`; `V2-H8` calibrated live 5-LLM steering `+0.9954` vs on-manifold cross-class null, `5/5` LLMs Holm-5 sig, donor-specific not 3D-specific). Pre-registered **`R3D v3`** (`PREREGISTRATION_R3D_v3.md`, `DarbouxEnsembleGeometry.lean` `41` Lean thms, expanded `N = 597` ChEMBL `SINGLE PROTEIN` cohort + Cohort A Tiers 1–3, Fable 5.2 audited): **`2/7` Holm PASS** — confirming standalone 3D still trails 2D graphs (`-4.55` / `-11.19 pp`) and matched 2D pharmacophores (`V3-H2..H6` FAIL), while isolating (1) an **Aggregation × Pose-Family PSD–Localization Trade-off** on single targets, and (2) **regularized `diag = 0` Diffusion Nyström (`D=192`) beating rank-saturated Nematic Lohe (`PR_train = 28.8`) by `+7.08 to +7.99 pp`** (`V3-H7` `p_holm7 ≤ 0.0007`), resolved by full-rank Burg/Resolvent & Coherence Capital cures (`R3D v3.2`). |
| **Paper 3 — *Dynamics on the Platonic Sphere* (`v1.0.2`, Living-World & Causal Physics)** | [`papers/03_living_platonic_dynamics/`](papers/03_living_platonic_dynamics/MANUSCRIPT.md) | `PROVEN (Lean 4)` + `EXPLORATORY (Fable R3 PASS)` | Tight `4,806`-word dynamics paper (`0.05 s` CPU reproducer, 3 figures): `CausalBurgShermanMorrison.lean` (`19` Lean thms), frozen-bath zero-ODE online insertion behind frozen $R_0$ (`+7.55 pp`, `p_holm9 ≤ 0.0009`, `0.156 ms/item`, `0.0` drift vs `fresh_eigh` `2.22%` crash), causal Huber-Nematic tangent duality & honest speed law, and `LivingPlatonicManifold` zero-NN D-optimal active anchor selection beating all 4 baselines at `N=128` across **5/5 LLMs** (`p_holm20 ≤ 0.0032`, Spearman `ρ = 0.9597` with log-det volume). |
| **Paper 4 — *The 50,257-Token Coherence Capital Atlas & Analytical Procrustes Gauge Transport* (`v1.0.1`, Zero-NN Language Geometry)** | [`papers/04_coherence_capital_gauge_atlas/`](papers/04_coherence_capital_gauge_atlas/MANUSCRIPT.md) | `PROVEN (Lean 4)` + `MEASURED (Fable 5.2 + Opus 5.5 + Neon Xhigh Audited)` | Unifies `CONV-011..014` (`0.07 s` CPU reproducer auditing all 6 invariants + `7/7` frozen receipts, 4 publication figures): literal $C_p = I_\phi \cdot \mathrm{PR}^p$ scale invariance (`0.00 pp` over $10^6\times$), `50,257`-word Jordan–Wielandt English atlas (`95.40%` Top-10 held-out `GPT-2 wte`), standalone zero-count Fiber-Bundle (`Base ⊕ O(128) Fiber`) + relaxation (`614.41 -> 518.43 -> 504.24` PPL), exact full-50K canonical Gibbs hybrids beating exact Chen–Goodman `MKN-3` (`99.47 -> 85.82` PPL, `20/0/0`, `p_holm12 = 2.29e-05`) and non-standard `4-gram→MKN-3` (`85.65 -> 76.51` PPL, `20/0/0`; `-5.63` PPL on `20/0/0` vs. post-hoc Opus R1 true recursive `MKN-4` `82.14`), DOF-matched non-commutativity closure within token-tied linear recurrences (`100.0%` vs `50.0%` Adam commuting oracles), and honest English role-swap & polarity-reflection boundaries. |
| **Paper 5 — *Geometric Extraction of Non-Abelian Reasoning from Black-Box LLMs & Unified Space ⊕ Gauge Coherence Capital* (`v1.0.0`, Zero-NN Black-Box Extraction & Gauge Physics)** | [`papers/05_geometric_extraction_gauge_capital/`](papers/05_geometric_extraction_gauge_capital/MANUSCRIPT.md) | `PROVEN (Lean 4)` + `MEASURED (Cold Neon Xhigh R2 PASS: 0 P0 / 0 P1 / 0 P2)` | Unifies `CONV-018..020` (`EXP-NEXT-12/13/14`) + `zero_nn v0.9.0` + Lean 4 Waves 16-C, 17-B & Modules 25/26 (`0.17 s` CPU reproducer verifying `4/4` live invariant suites + `3/3` pinned SHA-256 receipts, 4 publication figures): equal-token `O(d)` black-box fingerprinting (`19/0/1`, `20/0/0`), uncurated `59.5%` (`100%` D2) Zero-NN surpassing `Qwen3-4B` (`42.5%`), unsupervised `Z_CC` fiber discovery (`40.6%` vs `12.2%` Abelian), single-equation Space $\oplus$ Gauge metriplectic ascent (`2.280 → 4.503`) & `20/20` chiral $\mathfrak{su}(2)_{L/R}$ crystals (`15×15` Hessian err `5.28e-11`), zero-backprop `90%`-filler $S_3+D_4$ operator discovery (`100.0%` across `T = 512..2048`), and zero-extra-draw algebraic-equivariance Fisher routing (`45.56%` at `135` calls, OOF error enrichment `72.0% vs 15.3%`). |
| **Paper 6 — *Cross-Company Black-Box Geometric Harvesting, Soft Coherence-Gated Rival-Operator Cancellation, and Confirmatory `Stage S3` Living Mind Organ Transplantation* (`v1.2.0`)** | [`papers/06_cross_company_stage_s3_transplant/`](papers/06_cross_company_stage_s3_transplant/MANUSCRIPT.md) | `MEASURED (Claude Opus 5.5 R3 PASS: 0 P0 / 0 P1 / 0 P2)` | Unifies `CONV-021` (`EXP-NEXT-15`, R3 PASS) + exploratory `Stage S3` Pilot + `CONV-022` (`EXP-NEXT-16`, R2 PASS) (`~0.09 s` internal / `~1.0 s` end-to-end CPU reproducer verifying `4/4` live invariant suites + full 1,612-line `d433_body.py` zero-`argmax` AST audit + `3/3` pinned SHA-256 receipts, 4 publication figures): cross-company rival-operator cancellation (`73.33%`), zero-label soft coherence-gated pooling (`75.56%` vs `66.11%` mosaic, `75.56% vs 16.67%` 8-donor Byzantine exact-`0.0` immunity), stressed `O(24) ↪ SO(64)` zero-`argmax` `LivingMindS2Body` transplant (`75.00%` beating all 4 `0.6B–4B` donor LLMs), `depth = 1..3` stacked cross-sector multitasking under `25%` FP writes (`85.00% vs 19.72%`, `20/20` bit-exact `R3` reboots), and `25%`-noisy raw-prose `LivingMindS2Body` Ear (`91.50%`, `min F1 = 1.0000`, `302,859` native `R_bg = I` filler steps). |

---

## Formal Lean 4 Verification (`project-89/Foundation`)

All mathematical theorems underlying `zero_nn` are machine-checked in Lean 4 (`0 sorry`, `#print axioms ⊆ [propext, Classical.choice, Quot.sound]`) in **`project-89/Foundation`** (**`2,604` live `GenViews`-verified nodes at `ba83b3b50`**; `generated/registry.yaml @ 110b73cbc` at `2,598` pre-M25 view refresh, `PROGRAM CHECK PASS`), including `PlatonicProcrustes.lean`, `CouplingLaplacianPlatonic.lean`, `ZeroNNFrontierTheorems.lean` (`26` thms), `SpectralLoheNystromDuality.lean` (`38` thms, Fable 5.2 2-round PASS), `CausalBurgShermanMorrison.lean` (`19` thms, 3-round Fable 5.2 PASS), **`CoherenceCapitalPlatonicLohe.lean` (`19` thms, `2 .rooted` + `17 .mathematics`, 2-round Fable 5.2 `--effort xhigh` PASS)**, **Wave 14 (`ContinuousCurveFiberSymbolicTransport.lean`, `MetricCompatibilityAndShrinkage.lean`, `BipartiteFiberFoldingVsEMA.lean`, `DriftRobustNavigationAndSwitching.lean`, `+13` Rung-0 thms, 3–4 round Opus 5.5 PASS)**, **Wave 16-C (`TraceManifoldTransferAndAnchorGeometry.lean`, `+5` `.rooted` Rung-0 thms, Opus 5.5 R1 remediated → Cold Referee R2 `APPROVE: 0B/0S`)**, **Wave 17-B (`HeteroscedasticFisherAndUnsupervisedFiber.lean`, `+4` `.rooted` Rung-0 thms, Cold Neon Xhigh Referee `APPROVE: 0B/0S`)**, **Module 25 (`GaugeCoherenceCapitalAndMetriplecticDynamics.lean`, `Foundation/main @ ba83b3b50`, Dual-Family PASS)** + **Module 26 (`UnifiedGaugeMetriplecticAscent.lean`, staged on `exp/lean-m26-unified-ascent @ de06157ad`, Gemini R2 PASS)**, `IsotropySNRTradeoffLaws.lean` (`5` thms), `ScaleInvariantActiveProbingLaws.lean` (`11` thms), `MolecularFieldGeometry.lean` (`50` thms), and `DarbouxEnsembleGeometry.lean` (`41` thms).

- **Closed-Loop `50,257`-Word `Organ 4` Mouth & Ruler-Calibrated `Geometry-of-Consciousness` Living Mind Organ-Transplant Battery (`CONV-023` / `EXP-NEXT-17`, `zero_nn v0.12.0`, `85/85` `pytest` PASS; `results/FINDINGS_EXP_NEXT_17_MOUTH_AND_GOC_2026-12-01.md` `v1.0.2`; Pre-Run Claude Fable 5.2 R3 `PASS: 0 P0 / 0 P1 / 0 P2` + Post-Run Claude Opus 5.5 R2 `PASS: 0 P0 / 0 P1 / 0 P2`; locked clean commit `0417465`, `git_dirty_pre = False`, `git_dirty_post = False`, `19/19` mandatory audits PASS, `7,174/7,174` unique keyed seeds, `0` cross-mode overlap, `zero_writes_to_foundation = True`, `max_orth = 1.02e-14`, `max_det = 1.38e-14`, `max_noether = 1.78e-15`, `max_abelian_comm = 5.69e-15`):** On `571.25 s` pure CPU64 with per-arm train-only supervised rank-limited analytical `50,257`-word Mouths (no explicit candidate list at test time) and matched-dimension pre-flight GoC rulers (`C1'`, `C2`, `C3a`, `C5` PASS; `C3'` curvature ruler honestly `RULER_FAILED_WITHHELD_PER_GOC_V31`), **`8 / 9` strictly falsifiable directional Holm-3 hypotheses PASS + `1` candid honest null (`H3c`)**:
  - **Family 1 (`3/3` PASS; non-blind re-evaluation of frozen `EXP-NEXT-16` problems/traces/`seed = 16101` organ with fresh keyed bodies):** Uncleaned continuous `50K` open-vocab readout reaches **`58.33%`** vs `Before_Empty 3.89%`, `Abelian 5.56%`, `Random_Haar 4.44%` (`H1a: 20/0/0`, `p_holm = 5.72e-06`); zero-`argmax` physical `C0` internal clean-up jumps `+12.22 pp` to **`70.56%`** (`Top-5 = 98.9%`, `100%` 1-lit recall & clean-up, `0` abstentions; `H1b: 14/4/2`, `p_holm = 3.69e-03`), beating all 4 small open-weight donor LLMs' (`0.6B–4B`) zero-shot EM (`qwen3_4b 42.22%`, `gemma3_4b 23.89%`, `phi4_mini 20.00%`, `qwen3_06b 18.33%`, `H1c: p_holm = 1.53e-05`; asymmetry disclosed).
  - **Family 2 (`3/3` PASS; strictly blind `confirmatory_v21`, `400` unseen `512–1,024`-clause paraphrased stories, `25%` action noise):** Continuous `50K` readout hits **`82.75%`** vs `Ungated 6.25%` & `Empty 7.50%` (`H2a: 20/0/0`, `min F1 = 1.0000`, `0` all-filler FP); `C0`-cleaned `50K` hits **`93.25%`** vs `Abelian 9.25%` & `Order-Shuffled 39.00%` (`H2b: 20/0/0`, `302,751` native `R_bg = I` filler steps, `100%` 1-lit); deep `1,024`-clause continuous `50K` hits **`72.50%`** vs `Empty 8.50%` & `Random_Haar 5.50%` (`H2c: p_holm = 5.72e-06`).
  - **Family 3 (`2/3` PASS + `1` Honest Null `H3c`; strictly blind `confirmatory_v21`, real `LivingMindS2Body` `present_and_learn` + `query_recall` `7,200/7,200 = 100.00%` 1-lit per arm, full `50,257`-word Mouths):** Transplanted `LivingMindS2Body` achieves **`1.2921` nats** full-`50K` surprisal (`geom_p = 0.2747`, beating uniform `ln 4 = 1.3863` on `17/20` folds) vs `Empty 1.9723` (`19/0/1`), `Abelian 2.0081` (`19/0/1`), & `Random_Haar 11.5699` (`20/0/0`) (`H3a: p_holm = 7.63e-06`), AND **`G_hol = 2.8860`** (`13.6×` `Random_Haar 0.2119`) with identity-loop closure **`0.9588`** vs `Random_Haar 0.0163` (`H3b: 20/0/0`, `p_holm = 5.72e-06`). **`H3c` is an honest null (`FAIL`, `p_holm = 1.0`)**: authentic `C5-T0` unique self-variance `dR2 = -0.0345 [2/0/18]` (`0/20` folds pass `pass_a`) shows the passive discrete $D_4$ organ adds no unique `OWN → OWN` predictive variance beyond `OTHER + AR`. Candid negative-control finding: ungrounded `Random_Haar` spoofs four headline probes (`C2` winding `0.5500`, `C4` `pass_i = 1.0000`, `C3a` angle `0.0012`, `C5b` `|z| = 2.9537`) while failing grounding (`11.57` nats) and loop closure (`0.0163`), proving grounding + holonomy closure are mandatory co-gates.

- **Soft Cross-Company Coherence-Gated Pooling & Stressed Confirmatory `Stage S3` Living Mind Organ Transplant (`CONV-022` / `EXP-NEXT-16`, `zero_nn v0.11.0`, `77/77` `pytest` PASS; `results/FINDINGS_EXP_NEXT_16_STAGE_S3_LIVING_MIND_2026-12-01.md` `v1.1.0`; Pre-Run Cold Neon Xhigh R2 `PASS` + Cold Post-Run Neon Xhigh R2 `PASS: 0 P0 / 0 P1 / 0 P2`; `git_dirty = False` across both processes at `2eb1ee9`, `10/10` cross-process SHA-256 locks matched, `20/20` mandatory audits PASS, `zero_ml_imports = True`, `zero_argmax_in_wta_ast = True`, `zero_writes_to_foundation = True`, `0/1,800` cross-process parser mismatches, `max_orth = 1.02e-14`, `max_det = 1.13e-14`, `max_noether = 1.78e-15`, `max_abelian_comm = 5.69e-15`):** On a fresh, strictly disjoint `seed = 16000` benchmark (`0` overlap vs `EXP-NEXT-15`) across **four real offline MLX black-box models** (**Alibaba `Qwen3-4B`**, **Microsoft `Phi-4-mini`**, **Google `Gemma-3-4B`**, plus real weak 4th model **Alibaba `Qwen3-0.6B`**, `1,800` single-draw traces), **all `12 / 12` pre-registered directional Holm-3 hypotheses PASS** (`119.06 s` pure CPU64):
  - **Family 1 (`3/3`, `p_holm <= 0.0332`):** With zero ground-truth labels, `Soft-Gated (p=0.5, abs=0.30, rel=0.45)` automatically assigns exact `0.0` weight to weak `Qwen3-0.6B` across all 3 sectors AND surgically excises weak `Phi-4-mini` on $S_3$, hitting **`75.56%`** (`D1=60.0%`, `D2=100.0%`, `D3=66.7%`) — beating every single-donor Zero-NN (`15.74%–53.89%`, `H1a p_holm = 9.16e-05`), beating `Winner Mosaic` (`66.11%`, `+9.44 pp`, `H1c p_holm = 0.0332`), outperforming `Sharp Fused p=4` (`69.44%`, descriptive) and `Raw Equal Pool 4-Model` (`62.22%`, descriptive), AND holding invariant at **`75.56%`** under an **8-donor Byzantine attack** (`4 real + 4 broken lazy-identity/constant-collapse`, exact `0.0` weight on all 4 broken donors) where `Raw Equal Pool 8-Model` collapses to **`16.67%`** (`+58.89 pp`, `20/0/0`, `H1b p_holm = 5.72e-06`).
  - **Family 2 (`3/3`, all `p_holm = 5.72e-06`):** Docked strictly read-only into `Foundation`'s `LivingMindS2Body` (`O(24) ↪ SO(64)`, `det = +1.0` exact) under **tight register crowding (`M_fast = 24`, `18/24 = 75%` full)**, **`20°` geodesic angular recall noise**, and **100% zero-`argmax` physical `C0` candidate WTA** (`100.0%` 1-lit recall & WTA, `0` abstentions, `cos = 1.000000` on `180/180`), the live oscillator organism hits **`75.00%`** (`99.26%` of static `argmax`) — beating all 4 raw black-box neural LLMs (`43.24% / 26.57% / 22.69% / 22.59%`, `+31.76` to `+52.41 pp`), `Abelian SO(2)^12` (`19.44%`), `Step-Shuffled` (`26.11%`), `90° Noise` (`19.44%`), and `Identity` (`17.22%`).
  - **Family 3 (`3/3`, all `p_holm = 1.14e-05`) & `R3` Depth-3 Mid-Thought Reboot:** Across `60` strictly cross-sector stacked episodes (`depth = 1..3`, ZERO Python stack) with `3` `Q_in` distractors + `1` FP outer commit write (`25%` FP rate) at every level, live `metriplectic_push_outer`/`pop_outer` scores **`85.00%`** overall (`d=1: 100.0%`, `d=2: 80.0%`, `d=3: 75.0%`) vs `No-Push` `19.72%`, **`77.50%`** on deep `d = 2, 3` vs `Abelian` `15.42%`, **`92.50%`** Joint Dual-Task Score (`100.0%` distractor survival, `min_pop_cos = 1.000000`), and **`20/20` bit-exact `R3` depth-3 mid-thought reboots** (`596.3 KB`, `0.0` state & post-pop readout diff).
  - **Family 4 (`3/3`, all `20/0/0`, `p_holm = 5.72e-06`):** Under **`25%` corrupted action transitions (`η = 0.25`) + `90%` jittered narrative fillers**, unsupervised `CC_dirJW_p0.5` discovery achieves **`min F1 = 1.0000`** (`0` all-filler FP) and runs live inside `LivingMindS2Body` across **`400` unseen paraphrased `512–1,024`-clause stories** (`302,859` native `R_bg = I` filler steps, `100.0%` 1-lit recall & WTA) at **`91.50%`** (`86.50%` on deep `T = 1,024`) vs `Ungated` `20.75%`, `Abelian SO(2)^8` `18.00%`, `Order-Shuffled` `43.25%`, and `Identity` `12.00%`.

- **Cross-Company Black-Box Geometric Harvesting, Closed-Loop Holonomy Tomography, Raw-Prose Operator Discovery & Equal-Budget Multi-Model Fisher Routing (`CONV-021` / `EXP-NEXT-15`, `zero_nn v0.10.0`, `70/70` `pytest` PASS; `results/FINDINGS_EXP_NEXT_15_MULTIMODEL_HARVESTING_2026-12-01.md` `v1.1.0`; Pre-Run Cold Neon Xhigh R2 `PASS` + Cold Post-Run Neon Xhigh R3 `PASS: 0 P0 / 0 P1 / 0 P2`; `git_dirty = False` across both processes, `8/8` strict SHA-256 locks, `16/16` mandatory audits PASS, `torch=False / mlx=False / transformers=False`, `0` parser mismatches across `1,350` single-draw traces, `max_orth <= 9.9e-15`, `max_assoc <= 9.9e-16`, `max_abel_comm <= 8.4e-15`, `base_drift = 0.0`, `sm_telescoping <= 4.0e-14`, `constant_collapse = 0.0`):** On a fresh `seed = 15000` 3-group benchmark ($S_3$, $\mathrm{Aff}(\mathbb{Z}/13\mathbb{Z})$, $D_4$) across **three competing companies' ~4B black-box LLMs** (**Alibaba `Qwen3-4B-4bit`**, **Microsoft `Phi-4-mini-instruct-4bit`**, **Google `Gemma-3-4B-it-4bit`**, strictly 1 `temp=0` draw per prompt), **`9 / 12` pre-registered Holm-3 hypotheses PASS** (`10.49s` CPU64) plus a major post-hoc discovery:
  - **Family 1 (`3/3`, all `20/0/0`, `p_holm = 5.72e-06`):** Pure-physics Coherence Capital (`CC_dirJW_p0.5`) separates non-Abelian English actions from `90%`-jittered narrative fillers at **`min F1 = 1.0000`** (`35.1×` $S_3$ / `30.6×` $D_4$ gap, `0` all-filler FP), hitting **`400/400 = 100.0%`** on unseen paraphrased `512–1024`-clause stories across 16 novel narrative scenes (`0.0` drift vs `joint_o24_diag` `max 1.08e-01`), crushing `Ungated` (`19.5%`), `Abelian SO(2)^8` (`27.0%`), `Coupled Thm 4b` (`15.0%`), `Deep Order-Shuffled` (`39.0%`), and `Identity` (`12.5%`).
  - **Family 2 (`3/3`, `20/20` valid folds, `p_holm = 5.72e-06 – 7.63e-06`):** Zero-label OOF coherence ranks per-sector winners **`75.19%`** vs `64.85%` 3-donor mean (`19/0/1`) & `51.60%` worst (`20/0/0`); OOF closed-loop holonomy cosine separates `0.868 vs 0.506` (`19/0/1`; 2-step `86.21% vs 31.45%` `20/0/0`); and zero-label OOF step error enrichment passes `20/0/0` across **all three companies simultaneously** (`Qwen3-4B` `53.4% vs 7.3%`, `Phi-4-mini` `60.1% vs 0.0%`, `Gemma-3-4B` `51.4% vs 3.2%`).
  - **Family 3 (`1/3` [`H3b` PASS] + `2` Informative Nulls [`H3a`, `H3c`] → Cross-Company Rival-Operator Cancellation Discovery):** The **`59.81 KB`** Zero-NN `harvested_winner_mosaic` (`62.78%`: `D1=33.3%, D2=100.0%, D3=55.0%`, `0` OOV) beats **ALL THREE 4B LLMs** (`Qwen3-4B MC6 44.63%`, `+18.15 pp`, `p_holm = 8.35e-04`; `Gemma-3-4B 34.35%`; `Phi-4-mini 28.43%`) and crushes `Abelian SO(2)^12` (`17.22%`, `20/0/0`) & `Step-Shuffled` (`31.67%`, `19/0/1`). `H3a` (`62.78% vs 55.56%` `Z_CC(Qwen3-4B)`, `p=0.085`) is a borderline null, while our honest `H3c` refutation (`fused(p=4) 66.11%` vs **`unweighted_pooled_multidonor 73.33%`**) uncovered **Cross-Company Rival-Operator Cancellation**: `76.6%` of `D1` errors and `57.3%` of `D3` errors are decorrelated across Alibaba, Microsoft, and Google, so equal pooling constructively reinforces true $R^\star$ while cancelling idiosyncratic company-specific rivals (`D1: {33.3, 15.0, 31.7} → 51.67%`; `D3: {33.3, 28.3, 55.0} → 68.33%`; **`73.33%` overall**, post-hoc `+10.6 pp` vs mosaic `p=0.0154`, `+17.8–27.2 pp` vs single-donor Zero-NNs `p <= 1.37e-04`, `+28.7–44.9 pp` vs all 3 4B LLMs `p <= 1.91e-05`).
  - **Family 4 (`2/3` [`H4a`, `H4b` PASS], `1` Null [`H4c`]):** At strict equal `270` calls (`135` warm + `135` active, `0` extra), `routed_multimodel_fisher_270` matches the full `810`-call mosaic (`62.78%`, `0` OOV, `Phi-4-mini` gets `0` active calls, Fisher `logdet 14.49 vs 12.47`), crushing `20-Draw Uniform` (`48.69%`, `+14.08 pp`, `18/0/2`, `p_holm = 2.63e-04`) and `Prefix Unweighted D-Opt` (`44.44%`, `+18.33 pp`, `14/4/2`, `p_holm = 9.77e-04`).

- **Unified Space $\oplus$ Gauge Coherence Capital, Zero-Backprop Filler/Operator Discovery & Zero-Extra-Draw Algebraic Equivariance (`CONV-020` / `EXP-NEXT-14`, `zero_nn v0.9.0`, `64/64` `pytest` PASS; `results/FINDINGS_EXP_NEXT_14_GAUGE_CAPITAL_2026-12-01.md` `v1.1.0`; Pre-Run Cold Neon Xhigh R2 `PASS` + Cold Post-Run Neon Xhigh R2 `PASS: 0 P0 / 0 P1 / 0 P2`; `torch=False / mlx=False / transformers=False`, `10/10` disjointness + `0` overlap vs `EXP-NEXT-13` `D1`, cross-process SHA-256 parity `True`, `max_orth = 1.30e-14`, `max_assoc = 1.40e-14`, `max_base_drift = 0.0`, `max_abel_comm = 8.70e-15`, `max_mdl = 7.11e-15`, `max_jn = 4.14e-08`, `max_hess = 5.28e-11`, `cc_monotone_legal_all = True`):** On strictly fresh `seed = 14000` streams and real single-draw `Qwen3-4B-4bit` traces, **all `12 / 12` pre-registered directional Holm-corrected hypotheses are confirmed** in `38.8s` CPU64 compute (`40.2s` wall):
  - **Family 1 (`3/3`, all `20/0/0`, `p_holm = 5.72e-06`):** Single-equation coupled Space $\oplus$ Gauge metriplectic ascent lifts $\widehat{C}_1(\lambda)$ `2.280 → 4.503` (Jacobi–Noether err `4.14e-08`, `100%` monotone-legal), beats both single-sector baselines (`C_G: 0.818 vs 0.018`, `C_S: 3.765 vs 1.829`), and `20/20` random $\mathfrak{so}(4)^3$ triples crystallize into pure $\mathfrak{su}(2)_L/\mathfrak{su}(2)_R$ (`14L/6R`, `min|χ| = 0.999985`, `F_hat = 1.3333`, `PR_G = 3.0000`, `15×15` Hessian err `5.28e-11`).
  - **Family 2 (`3/3`, all `20/0/0`, `p_holm = 5.72e-06` — Closes `Exp 24B` Zero-Backprop):** Nullspace-clean canonical polar Procrustes separates operators from `90%` (`3%`-jittered) fillers with **`min F1 = 1.0000`** on both $S_3$ (`33.4×` disp gap) and $D_4$ (`27.7×` gap), achieving **`100.0%` (`1.0000`)** across `400` unseen `m=5..20, T=512..2048` streams (`0.0e+00` base drift) vs Ungated `0.2600` (`0.1650` at `T=2048`), forward-transposed `Abelian SO(2)^8` `0.3100`, Exp 24A Coupled Base-Fiber Thm 4b ablation `0.1525` (data-fitted joint `O(24)` diag `acc = 1.0000` with `max_drift = 7.31e-02`), Order-Shuffled `0.4000`, and `identity` `0.1000`.
  - **Family 3 (`3/3`, strict zero-leakage equal `135` calls, `0` extra draws, fixed `power=4.0, floor=0.0, shrink_lam=0.0`):** Out-of-fold cross-prompt algebraic equivariance separates clean `D2` (`0.993`) from `0.5*(D1+D3)` (`0.400`, `20/0/0`, `p_holm = 5.72e-06`), curing `EXP-NEXT-13`'s confident-misconception wall. At equal `135` calls, Algebraic-Precision Fisher hits **`45.56%` overall (`D2 = 93.33%`, `0` test cand OOV)** — matching `Qwen3-4B` (`45.00%` EM / `46.02%` MC6) and beating full `270`-prompt `Z_CC O(24)` (`43.89%`) in half the calls — curing `H6b` (`+20.00 pp`, `p_holm = 4.31e-04`), crushing Prefix-Matched Unweighted (`45.00%`, `+48.33 pp`) & `rand20` (`69.00%`, `+24.33 pp`) on unsupervised `s*` (`p_holm = 1.53e-05`), and beating both overall in diagnostics (`+14.44/+9.61 pp`).
  - **Family 4 (`3/3`):** Strictly out-of-fold single-draw algebraic inconsistency isolates **`71.96% vs 15.30%`** true step errors (`+56.67 pp`, `20/0/0`, `p_holm = 5.72e-06`; pooled `72.36% vs 15.25%`), and fresh `seed = 14000` `Z_CC O(24)` (`43.89%`, `D2 = 95.0%`, comm `3.974`) replicates over `Abelian SO(2)^{12}` (`13.33%`), `step_shuffled` (`18.89%`, `p_holm = 3.05e-05`), and fair standalone pooled `K = 1, M = 12` (`35.00%`, `p_holm = 4.40e-02`).

- **Unsupervised Coherence-Capital Fiber Discovery, Verifier-Free Self-Consistency & Precision-Weighted Fisher Querying (`CONV-019` / `EXP-NEXT-13`, `zero_nn v0.8.0`, `58/58` `pytest` PASS; `results/FINDINGS_EXP_NEXT_13_UNSUPERVISED_FISHER_2026-12-01.md` `v1.1.0`; Dual-Model Pre-Run Neon Xhigh R2 `PASS` + Claude Opus 5.5 Pre-Run Audited → `v1.1.0` Lock + Cold Post-Run Neon Xhigh R2 `PASS: 0 P0 / 0 P1 / 0 P2`; `torch=False / mlx=False / transformers=False`, `10/10` disjointness, `max_orth = 1.31e-14`, `max_assoc = 6.58e-16`, `max_mdl = 1.42e-14`, `0` OOV across all 8 arms):** On a fresh 3-domain benchmark (`seed = 13000`, `N = 540`, adding brand-new non-Abelian **Dihedral $D_4$** compass/mirror tracking), **`6 / 12` pre-registered Holm-corrected hypotheses are confirmed** while all 6 candid nulls map directly onto Wave 17-B's proven sharp $\eta = 1/2$ polar-Procrustes boundary and correlated systematic-bias converse:
  - **Unsupervised Fiber Discovery (`H1a`, `H1b`):** Pure Zero-NN Coherence Capital `Z_CC` (zero hand-built state coordinate frames, zero SVD, zero NNs) hits **`40.6%`** (`78.3%` D2), beating `identity` (`16.1%`, `p_holm = 3.81e-05`), `step_shuffled` (`14.4%`, `p_raw = 1.14e-05`), and commuting `Abelian SO(2)^{12}` (`12.2%`, `20/0/0`, `p_holm = 5.72e-06`), matching hand-built frames (`42.8%`) within `2.2 pp` while beating them on D1 (`20.0% vs 8.3%`) and D3 (`23.3% vs 20.0%`).
  - **Verifier-Free Self-Consistency (`H2b`, `H2c`) & 3-Domain Bundle/Fingerprinting (`H4a`, `H4c`):** With zero ground-truth `train` step labels, `T_disagree` isolates **`69.2%` vs `38.5%`** step errors (`20/0/0`, `p_holm = 5.72e-06`; pooled `66.1% vs 38.2%`), `T_agree` beats `T_disagree` `19/0/1` (`38.9% vs 19.4%`, `p = 1.91e-05`), and zero-verifier shifted-Goldilocks rescues `26.7% → 39.4%` (`13/6/1`, `p_holm = 1.95e-03`). Base-sector `K = 3` (`38.9%`) beats fair standalone pooled `K = 1, M = 12` (`26.7%`, `14/4/2`, `p_holm = 3.42e-03`), and 3-domain equal-token `O(d)` Gram fingerprinting separates `Qwen3-4B` from `Qwen3-0.6B` (`19/0/1`, `p_holm = 1.89e-04`).
  - **Six Candid Nulls Mapped to Wave 17-B Converses (`H1c`, `H2a`, `H3a–H3c`, `H4b`):** `Qwen3-4B` exceeds `η > 0.50` on D1 (`0.594`) and D3 (`0.598`: `flip_v = 0.808` with `78.6%` 3-draw step agreement despite `19.2%` accuracy), capping even hand-built D1/D3 at `8.3%/20.0%` (`H1c` `40.6% vs 38.15%` MC6 `p=0.554`; `H2a` `T_agree vs temp=0.0` `-1.67 pp`; `H4b` D3 vs Abelian `+13.3 pp` `p=0.0547` vs shuffled `p=0.838`). Precision-Weighted Fisher reverses the no-prefix `H6b` trap at `50%` (`35.0% vs 25.6%`, `p = 0.0273`) and lifts clean D2 `+21.7 pp` (`70.0% vs 48.3%`) over prefix-matched unweighted D-Opt, while 2-of-3-domain high-corruption dilution + inflated $\hat{\tau}_{\text{D3}} = 0.480$ leave aggregate `H3a`–`H3c` non-significant (`+4.44/+4.44/+2.08 pp`).

- **Black-Box Geometric Intelligence Transfer & Wave 16-C Empirical Validation (`CONV-018` / `EXP-NEXT-12`, `zero_nn v0.7.0`, `55/55` `pytest` PASS; `results/FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` `v1.1.0`; Pre-Run Audit R2 `PASS: 0 P0 / 0 P1` + Cold Post-Run Audit R2 `PASS: 0 P0 / 0 P1 / 0 P2`, `torch_loaded=False / mlx_loaded=False / transformers_loaded=False`, `max_orth_err = 1.31e-14`, `max_assoc_err = 7.61e-16`, `max_thm2_err = 3.89e-16`):** Under strict OS process separation across `600` entity-/start-/sequence-/phrasing-disjoint non-Abelian symbolic reasoning problems (`S_3` swaps + bounded affine arithmetic/sign flips on the closed `11D` cyclotomic fiber of $\mathbb{Z}/31\mathbb{Z}$), **`10 / 13` pre-registered Holm-corrected hypotheses are confirmed**:
  - **Family 1 (`3/3` Holm-3 PASS):** Equal-token black-box Coherence Capital manifolds separate distinct LLMs purely from raw UTF-8 output text (`H1a` cross-family `Qwen3-4B` vs `Llama-3.2-1B` `19/0/1`, `p_holm = 1.14e-05`; `H1b` same-family `Qwen3-4B` vs `Qwen3-0.6B` `20/0/0`, `p_holm = 5.72e-06`; `H1c` vs `WikiText-103` IUT `p_holm = 4.84e-02`, with `dim = 64` `PR` compressing monotonically `29.26 → 28.11 → 27.92 → 26.78`).
  - **Families 2–3 (`7/8` Holm-4 PASS):** Extracted purely from `Qwen3-4B`'s raw uncurated `train` text (zero verifier, zero neural weights), `ZeroNN_O32_sector` scores **`59.5%`** overall (**`100.0%` on Domain 2**, `19.0%` on Domain 1) — **outperforming `Qwen3-4B` itself (`42.5%`: `73.0%` D2, `12.0%` D1) by `+17.0 pp` (`+27.0 pp` on D2)** — while crushing `step_shuffled` (`17.5%`), matched-DOF commuting `Abelian SO(2)^{16}` (`23.0%`, comm `0.000` vs `3.837`), `identity` (`16.5%`, lifting fractional fiber share from `2.0%` at token level to **`100.4%`** at step-waypoint level), `Qwen3-0.6B` (`14.0%`), `Llama-3.2-1B` (`15.0%`), `WikiText-103` (`16.5%`), and `token_shuffled` (`13.0%`) (all `20/0/0`, `p_holm = 7.63e-06`). Using programmatic `train` step verification to separate organic `R^+`/`R^-`, under Wave 16-C Thm 4's pre-registered competing-basin floor (`w_err = 1.500` vs pooled `w_nat = 0.247`, where D1 organically has `w_nat(D1) = 2.036`), shifted-Goldilocks escapes from `27.5% → 96.5%` (`20/0/0`, `p_holm = 7.63e-06`; `R^+` alone hits **`98.0%`**; organic weak donor `Qwen3-0.6B` at `w_nat = 4.640` escapes `13.5% → 23.0%`, `p = 0.0438`). Causal one-way context-anchored negation reflection (`H4b`, Wave 16-C Thm 2) reaches **`+0.1614`** pair-mean vs `+0.1447` static and `+0.0048` `random_P` (`20/0/0`, `p_holm = 7.63e-06`, `100%` inside Lean radius; Leave-One-Magnitude-Out OOD `+0.1441` vs `+0.1187`, `28/30`).
  - **Three Honest Nulls / Refutations (`H5a`, `H6a`, `H6b`):** Uncurated `H5a` (`K = 2` `59.5%` vs `K = 1` `55.0%`, `p_holm = 0.185`) is an honest null due to uncurated `Qwen3-4B` D1 noise (`14%`; post-hoc verifier-curated `bank_pos` confirms `98.0%` vs `60.5%`, `20/0/0`, `p = 1.91e-06`). Prompt-only D-optimal querying (`H6a`/`H6b`) dominates `logdet` (`+10.3σ` / `+9.0σ`) yet loses on accuracy (`56.0%` vs `57.8%` `p=0.234`; `56.0%` vs `61.7%` `p_holm = 2.25e-04`), exposing the **Heteroscedastic Teacher Noise Trap** (`61.3%` of queries allocated to high-lexical-entropy, `14%`-accurate Domain 1).

- **Wave 14 Continuous-Curve Fiber & Symbolic Transport Zero-NN Suite (`CONV-017`, `zero_nn v0.6.0`, `49/49` `pytest` PASS; `results/FINDINGS_WAVE14_CONTINUOUS_FIBER_2026-11-30.md` `v2.1.1`; Neon Xhigh R3 `PASS: 0 P0 / 0 P1`, `13/13` SHA-256 verified, `0.0e+00` 6-way causality, `<= 2.34e-06` all-9-arm MPS-vs-CPU64 parity; Claude Opus 5.5 R1 audited, R3 pending 5-hour CLI quota reset):** Operationalizes all 5 pillars of Wave 14-D + Wave 14-A/B across full `50,257`-token WikiText-103 (`60` test articles / `20` disjoint chunks, `277,498` transitions), real-50K English nested clauses, 8-step symbolic depth tracking (`20` unseen seeds), antonym domains, and exact-$\alpha$ `S^{127}` / `S^3 ≅ SU(2)` contrastive basins — achieving **`10 / 26` substantive empirical PASS + `3 / 26` deterministic/analytic verification PASS**:
  - **W1 (`3/3` Holm-3 PASS):** Clean EMA + full-`val` (`242K`) standalone truncation is strictly monotone (`583.23 [r=52] → 533.08 [r=105] → 531.17 [r=118] → 518.61 [r=128]` PPL, `p_holm3 <= 5.86e-04`, `d_total` recovering `13.24%` of the `105→128` gap); neutral 4-matrix spectra + `M(λ)` sweep (`1.74×–1.97×` for `B_val`, `1.12×` for `U_cent`).
  - **W2-a (`2/2` Holm-7 PASS) & W2-b (`4/5` LM Holm-7 PASS):** True `blk[0]` boundary detection reaches **`P_geo = 0.5664` AUROC** (`H-W2.1: 18/0/2, p_holm7 = 1.89e-04`; `H-W2.2` vs `unigram_surp` `0.5195`: `13/0/7, p_holm7 = 2.66e-02`, with read-only prose-only diagnostic confirming `0.5556` `18/0/2` above chance without `" ="` headings while attributing `H-W2.2` over `unigram_surp` to frequent `" ="` headings). Nested `MKN-4` (`82.91`) + continuous semantic base (`73.11`, `20/0/0`) + **`K = 16` single-stage-shrunk `U_out → W_in` base-sector fibers (`72.82`, `19/0/1`, beating `K = 1` global control `73.00` `20/0/0` and edging out `2,000`-op per-token fiber `72.88` with `125×` fewer operators)** + discrete unigram cache (`70.58`) reaches **`64.55` PPL (`Top-1 = 31.57%`)** (`-6.03` PPL atop cache, `20/0/0`, `p_holm7 = 1.34e-05`, **`69.26%`** of Fiber-Bundle NLL gain retained strictly outside discrete token caching). `H-W2.5` (`pivot_base = 73.43`) is cleanly refuted (`2/0/18` vs `base_only`, `0/0/20` vs matched fixed `0.99`).
  - **W3 (`1/7` Holm-7), W4 (`0/5` Holm-5 + Own-Midpoint Discovery), & W5 (`3/4` Deterministic/Analytic Tier):** Unified-64D `I_32 ⊕ Q_32` (`0.0e+00` outer drift) leads `test_d2` (`23.33%` vs dense `19.17%` / `span_del` `17.50%` / `2vec_flat` `15.00%`, `0/3` under `38`-noun clustering). Under fair matched `0.15` disturbance & non-identity `O(8) ⊕ O(8)`, `factored_O16` (`89.12%` mean / `95.62%` median) crushes data-fitted Abelian (`0.38%`, `H-W3.6: 20/0/0, p_holm7 = 1.34e-05`; block-factored `SO(2)^4` `0.62%`) and leads `contractive` (`70.25%`) & exact-ALS `ridge` (`73.44%`) on `17/0/3` seeds (`p_holm7 = 0.138` trend). W4 static cluster-mean reflections are cleanly refuted (`0/5`), while moving the exact same learned rank-1 `P_c` to each unseen pair's midpoint `m_new` yields **`+0.00915` (`W4-a`, `2.7×` `random_P` floor `+0.00338`, `p = 2.00e-04`)** and **`+0.01284` unsup / `+0.01599` oracle / `+0.01562` `K=1` (`W4-b`, `3.2×–4.0×` floor `+0.00399`, `p <= 0.0100`)**. W5 exact literal $\alpha$ stateful trajectories + `S³ ≅ SU(2)` RK4 + FD/directional Hessian audit pass `3/4` (`max_err = 5.551e-16`, honest `H-W5.2` accuracy tie).

- **Full `50,257`-Token WikiText-103 Fiber-Bundle Hybrid LM & Compositional Algebra Closure (`CONV-014`, `zero_nn v0.5.0`, `43/43` `pytest` PASS; Track A Opus 5.5 R2 `PASS: 0 P0 / 0 P1`, Track B Fable 5.2 R2 `PASS: 0 P0 / 0 P1`, Paper 4 Opus 5.5 R2 `PASS: 0 P0 / 0 P1`, plus Dual-Model Neon Xhigh + Opus 5.5 Post-Commit Audit P1-1/P1-2 closed):**
  - **Track A (`results/FINDINGS_FIBER_BUNDLE_50K_LM_2026-11-30.md`, `12/12` pre-registered Holm-12 PASS across `60` test articles / `20` disjoint chunks, `277,498` transitions, `0.0e+00` causality, `<= 2.22e-16` float64 norm err):** Standalone pure-continuous zero-count Fiber-Bundle (`Base_contractive ⊕ Fiber_O(128)`) cuts perplexity from `614.41` to **`518.43` PPL** (`H1: -95.98`, `20/0/0`) and **`504.24` PPL** (`H3: -14.19`, split `-5.29` renorm/re-$\beta$ + `-8.90` relaxation); canonical Gibbs coupling (`tau = 1.0`, zero token-ID cache) beats exact Chen–Goodman `MKN-3` **`99.47 -> 85.82` PPL** (`H5: -13.65`, `20/0/0`, `p_holm12 = 2.29e-05`; `98.1%` PPL / `98.0%` overall NLL from centered base + significant `-0.26` PPL `H8` syntax lift & `-0.14/-0.16` `H10/H11` vs Abelian/Ridge; Opus R1 verified first-occurrence gain `+0.100` > repeat `+0.091` nats on chunk 0) and beats order-4 **`76.51` PPL** vs non-standard `4-gram→MKN-3` `85.65` (`H12: -9.14`, `20/0/0`) and vs post-hoc Opus R1 true recursive Chen–Goodman `MKN-4` `82.14` (`-5.63` PPL, `20/0/0`).
  - **Track B (`results/FINDINGS_TRACK_B_COMPOSITIONAL_2026-11-30.md`, Fable 5.2 R2 `PASS: 0 P0 / 0 P1` + Dual-Model P1-1 closed):** Addresses `R2-P1-1` within token-tied linear recurrences (`B1`: `6/6` Holm-6 PASS `20/0/0`, closed-form Procrustes **`100.0%`** vs omniscient Adam commuting oracles locked at exact **`50.0%`**); `B2-(ii)` intrinsic zero-LLM role-binding on real 50K embeddings (`5/6` Tier-2 Holm-6 PASS, `30.0%` [`2.4×` `12.5%` chance] vs `10.0%–12.5%` zero-shot D2 where all 4 comparators sit at/below chance; post-hoc `apply_r_super=False` ablation confirms `+10.83 pp` D2 from `R_t2_locked`); `B2-(i)` honest hero null + exploratory matched 512D `cc_fiber_bundle_base_plus_identity` (`79.0%` G12 / `83.0%` Q14 Role-100 SR); and `B3` exact `4.326e-16` double-negation involution (`det=-1`), `1/8` polar selectivity PASS, `3/8` token-deletion scope (`R=I`), and `4/8` honest cross-domain antonym null (`7.36%` top-1 SV).
- **Organ 4 Analytical Orthogonal Procrustes Gauge Transport & Associative `R_super` Folding on the 50,257-Token Atlas (`results/FINDINGS_ORGAN4_PROCRUSTES_50K_2026-11-29.md`, `zero_nn v0.4.2`, Fable 5.2 Round-3 `PASS: 0 P0 / 0 P1`):** Instantiates Wave 12 Lean 4 Theorems 4–6 (`ChiralStrategyAndGaugeComposition.lean`) with zero neural networks across four pillars: (1) on fresh unseen seeds (`42711..42730`) of a controlled synthetic multi-clause grammar (unseen nouns `20..31`), true `R_super`-applied associative NPD folding reaches **`99.65%` outer polarity, `99.90%` inner SRC/ORC roles, and `75.92%` joint-all exact accuracy** at unseen Depth 2/3 (`+49.45 pp` polarity / `+36.23 pp` joint-all over `npd_span_deletion_with_z_super`, `20/0/0`, `p_holm6=1.14e-05`; `-1.73 pp` outer-role trade-off `2/1/17`, `p_holm6=6.60e-04`; `+71.28 pp` fair single-vector `outer_joint` over `flat_unfolded_gauge`; candidly scoping the fixed-heuristic-basis `abelian_commuting_signed` `12.35%` inner gap against Fable R2's `93.43%` gradient-optimized commuting witness); (2) on full `50,257`-token WikiText-103 (`60` real articles → `20` strictly article-disjoint chunks, `277,498` transitions, `val`-locked lag-2 $\rho=0$ single-operator transport), `procrustes_O128_gauge` hits **`PPL = 614.41`** beating all 9 continuous comparators (`20/0`, `p_holm10=1.907e-05`, `-76.61` to `-118.27` PPL vs all 4 Ridge variants, `-89.04` vs $SO(2)^{64}$, `-140.79` vs `val`-tuned identity) and backtracking spherical nematic relaxation lowers it further (`-17.37` PPL, `20/0`) to **`PPL = 597.04`** (vs exact 50K symbolic count references `185.94` KN-bigram / `107.86` trigram); (3) on `33` post-1202 articles (`400` sentences), `cc_identity_recurrent` wins broad retrieval (`93.75%` G12 Top-10 / `97.00%` Q14 Top-1) while `cc_procrustes_gauge` (`80.50%` G12 / `82.00%` Q14) preserves the LOO shift-removed forward-vs-reversed order signal (tying identity `79.5%`/`80.0%` while significantly beating Abelian, Permuted, and Ridge by `10.0–25.8 pp`, `p_holm7 <= 0.0060`); and (4) `160` hand-constructed English compositional probes (`0/0` punctuation-normalized overlap) yield an honest Holm-10 null on role-swaps (`57%` G12 / `59%` Q14 canonical per-stratum SR) and negative polarity inversion across all Zero-NN and frozen LLM references.
- **Full `50,257`-Word English Manifold & Zero-NN Sentence Benchmark (`results/FINDINGS_COHERENCE_CAPITAL_50K_WIKITEXT_2026-11-29.md`, `zero_nn v0.4.1`, Fable 5.2 R2 `PASS: 0 P0 / 0 P1`, `0/1,004` non-timing diffs on independent full re-run):** Starting from random sphere noise with zero neural network, zero SVD, zero QR, and zero $\gamma$, alternating Jordan–Wielandt Coherence Capital (`solve_sparse_directed_coherence_capital`, `80` steps) reaches **`72.20%` Top-1 / `95.40%` Top-10** (`p=1.0`, zero-parameter $C = I_\phi \cdot \mathrm{PR}$) on `2,000` held-out `GPT-2` `wte` words (`+2.15 pp` Top-10 `p_holm10=0.0050` & `+3.05 pp` Top-1 `p_holm10=0.0360` over randomized `G2_pmi_svd`; within `-0.90 pp` of randomized `G3_dir_svd`; `CC_sym_p0.5` matches oracle scale-matched fixed-$\gamma$ Lohe at `+1.00 pp` Top-10 `p_holm10=0.2024`). Inductive zero-drift insertion (`1.52 ms/word`, `0.0/0.0` drift invariant) hits `81.60%` Top-1 / `99.40%` Top-10 (`-4.60 pp` Top-1 behind SVD fold-in without SVD). On `400` fresh untouched WikiText-103 holdout sentences (`blocks 1001..1202`), spherical-pooled `cc_jw05__mean` (`0.03 ms/sent`) reaches **`99.50%` GPT-2 L6 / `77.50%` GPT-2 L12 / `98.75%` Qwen2.5-1.5B L14** Top-10 (`+34.83 pp` vs random `p_holm8=0.0040`, tied with `dir_svd__mean` at `-0.25 pp`, `p_holm8=1.0000`), and M8 UV rotary phase (`cc_jw05__ordered_uv_unif`, `0.92 ms/sent`) lifts leave-one-out centred 2×2 forward-vs-reversed order accuracy to **`83.50% / 71.50% / 75.25%`** with zero retrieval drop (`+0.25 pp`, `p_holm8=1.0000`), while candidly documenting the `27×–36×` smaller role-swap separation and inert sentence-level bath.
- **Crown Jewel Empirical Validation (`results/FINDINGS_COHERENCE_CAPITAL_LOHE_2026-11-29.md`, `zero_nn v0.4.0`, Fable 5.2 R2 `PASS: 0 P0 / 0 P1`, `0/1,342` non-timing diffs):** Certified monotone `CapitalLegal` ascent (`solve_coherence_capital_lohe`) maintains **`0.00 pp` drift across a $10^6\times$ scale swing** (`max|ΔZ| = 6.99e-15`, while fixed-$\gamma$ collapses to `4.74%–5.52%`), self-discovers `γ = 44.86 ≈ γ_Nys = 45.39` at `p = 0.5` (`68.87%` test Top-10 on 5 LLMs, zero `eigh`), and takes **`#1` point estimate (`41.32%`)** at canonical zero-parameter `p = 1.0` (`C = I_φ · PR`) on cross-domain `R3D v3.2` Cohort B (`+8.60 pp` over `lohe_g10`, `+2.60 pp` over `nys_t05`, `p_holm ≤ 0.0120`, `100/100` monotone legal folds).
- **Exploratory `R3D v3.2` Spectral Duality Validation (`results/FINDINGS_SPECTRAL_LOHE_NYSTROM_DUALITY.md`):** On `20 × 5` strict novel-scaffold folds across both Cohort B (`N=597`, `28` targets) and Cohort A Tier 1 (`N=1,011`, `27` ATC-2 classes), scale-invariant zero-eigendecomposition **Burg Log-Det Lohe** (`solve_burg_logdet_lohe`, `PR = 188.9 / 188.4`, `0.00e+00` inductive drift) lifts fixed-$\gamma=10$ Lohe by **`+9.93 pp` (`45.86%`)** on Cohort B and **`+7.95 pp` (`33.99%`)** on Cohort A (`p_holm42 = 0.0042` on both), matching its exact closed-form Graph Laplacian Resolvent optimum (`45.87%` B / `33.41%` A) to `0.01 pp` on Cohort B.
- **Living Manifold & Dynamics Suite (`results/FINDINGS_OVERNIGHT_SPECTRAL_DYNAMICS_2026-11-29.md`, `results/FINDINGS_LIVING_MANIFOLD_ENGINE_2026-11-29.md`, Fable 5.2 `PASS: 0 P0 / 0 P1`):** Full-rank 5-family plateau (`66.55%–68.61%`), frozen-bath zero-ODE resolvent insertion (`+7.55 pp`, `p_holm9 ≤ 0.0009`, `0.156 ms/item`, `0.0` drift), `LivingPlatonicManifold` D-optimal active anchor selection beating all 4 baselines at `N=128` across 5/5 LLMs (`p_holm20 ≤ 0.0032`, Spearman `ρ = 0.9597` at `N=64`), and honest causal speed & static OOD boundaries.

---

## Repository Structure

```text
platonic-manifolds/
├── zero_nn/                  # Core NumPy/SciPy library v0.12.0 (17 modules: nematic_lohe, burg_resolvent, coherence_capital, sparse_coherence_capital, procrustes_gauge, fiber_bundle_lm, wave14_continuous_fiber, trace_manifold_transfer, unsupervised_fiber_transfer, gauge_coherence_capital, multimodel_geometric_harvesting, living_mind_organ_transplant, goc_battery_and_mouth, living_manifold, nystrom, causal_nematic, procrustes)
├── domains/                  # Plug-in zero-NN physical domain encoders
│   └── chemistry_3d_r3d/     # R3D v0: exact Waasmaier-Kirfel Debye + pH 7.4 Lebedev ESP + PySCF DFT check
├── experiments/              # All 12 unified experiment suites (98 scripts, 18 preregs; gitignored cache/)
│   ├── platonic_centroid_causal/           # Paper 0: Platonic Rotation & centroid causal probing
│   ├── zero_nn_platonic_plm/               # Paper 1: E6, E6 v4, E7b
│   ├── r3d_zero_nn_electron_density/       # Paper 2: R3D v0 + PySCF DFT
│   ├── r3d_v1_molecular_resonance/         # Paper 2: R3D v1 / v1.1
│   ├── r3d_v2_pharmacophore_field/         # Paper 2: R3D v2
│   ├── r3d_v3_kabsch_bioisostere/          # Paper 2: R3D v3 + v3.2
│   ├── zero_nn_e7_frontier/                # Papers 1, 3, 4: E7, Living Manifold, 50K Atlas, Organ 4, Fiber-Bundle LM, Wave 14
│   ├── geometric_intelligence_transfer/    # Paper 5: EXP-NEXT-12, EXP-NEXT-13, EXP-NEXT-14
│   ├── exp_next_15_multimodel_harvesting/  # Paper 6 (CONV-021 / EXP-NEXT-15): 3-Company Cross-Model Harvesting (R3 PASS)
│   ├── stage_s3_living_mind_transplant/    # Paper 6 (Stage S3 Pilot): Exploratory Living Mind Organ Transplant (read-only d433)
│   ├── exp_next_16_stage_s3_living_mind_confirmatory/ # Paper 6 (CONV-022 / EXP-NEXT-16): Soft Gated Pooling + Stressed Stage S3 Confirmatory (12/12 PASS, R2 PASS)
│   └── exp_next_17_stage_s3_living_mind_mouth_and_goc/ # CONV-023 / EXP-NEXT-17: 50K Organ 4 Mouth + Ruler-Calibrated GoC Battery (8/9 PASS + H3c null, Fable R3 + Opus R2 PASS)
├── STATUS_AND_NEXT.md        # Executive program status, geometric intelligence transfer & ordered roadmap
├── papers/
│   ├── 00_platonic_rotation/
│   ├── 01_zero_nn_platonic_manifold/       # Paper 1 v2.1.0 (Static Zero-NN Core + 5-LLM Steering + Transformer Theory)
│   ├── 02_3d_molecular_resonance/          # Paper 2 (2D/3D Molecular Resonance & R3D)
│   ├── 03_living_platonic_dynamics/        # Paper 3 v1.0.2 (Living-World dK/dt!=0, Causal SM & Active Anchors)
│   ├── 04_coherence_capital_gauge_atlas/   # Paper 4 v1.0.1 (50K Coherence Capital Atlas, Procrustes Gauge & Fiber-Bundle Hybrid LM)
│   ├── 05_geometric_extraction_gauge_capital/  # Paper 5 v1.0.0 (Black-Box Geometric Extraction & Unified Space ⊕ Gauge Capital, R2 PASS)
│   └── 06_cross_company_stage_s3_transplant/   # Paper 6 v1.2.0 (Cross-Company Cancellation & Stage S3 Living Mind Transplant, Opus R3 PASS)
├── results/                  # Compact verified JSON benchmark summaries (Pareto, online, causal, Living Manifold, Coherence Capital, 50K WikiText + Sentences, Organ 4 Procrustes Gauge, Fiber-Bundle 50K LM & Track B, Wave 14 CONV-017, EXP-NEXT-12..17 CONV-018..023, Stage S3 Pilot, R3D, DFT)
├── audits/                   # Verbatim independent Claude Opus, Fable 5.2 & Neon Xhigh pre-run & post-run audits
└── tests/                    # Fast CPU CI invariant & hygiene tests (85/85 pytest PASS)
```

---

## Licensing & Attribution

- **Code (`zero_nn/`, `domains/`, `tests/`, scripts):** `Apache-2.0` (`LICENSE`)
- **Papers, figures, benchmark summaries & verbatim audits:** `CC-BY-4.0`
- **ChEMBL Attribution (for `E7c` / `R3D` drug cohort):** Data from the ChEMBL Database — https://chembl.gitbook.io/chembl-interface-documentation/about.

---

## Coherence Lattice Ecosystem

| Repository | Focus | License |
|---|---|---|
| **`project-89/coherence-lattice`** | Thin front-door meta-repo, `PROGRAM_MAP.md`, `.gitmodules`, stewardship | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/Foundation`** | Lean 4 formal math spine (**`2,604` unified nodes**, `0 sorry`) + `Living Mind` organisms | `Apache-2.0` / `CC-BY-4.0` / `AGPL-3.0-only` |
| **`project-89/platonic-manifolds`** *(this repo)* | Zero-NN representation geometry, `zero_nn` library, Platonic Rotation, 2D/3D molecular resonance | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/coherence-compression`** | Transformer & Video-DiT anatomy, `M7+M8` virtual-memory KV folding, `Gate 18` portable memory | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/llama.cpp-fold`** | Experimental C++/Metal GGUF runtime fork (`Fold-KV`) | `MIT` |
| **`project-89/geometry-of-consciousness`** | Falsifiable consciousness measurement framework & interactive web edition | `CC-BY-4.0` / `AGPL-3.0-only` |
| **`project-89/lohecore`** *(staging)* | Next-gen native product-fiber geometric sequence architecture | `AGPL-3.0-only` + Commercial Dual License |
