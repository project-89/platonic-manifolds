# Paper 3 (`v1.0.2`): Dynamics on the Platonic Sphere

> **Evidence tier:** `PROVEN (Lean 4)` + `PRELIMINARY / EXPLORATORY` (AI-assisted model-audit records, not independent human peer review).

Publication-ready arXiv preprint (`v1.0.2`), 3 publication-grade 300-DPI figures (`PNG` + `SVG`), 1-command CPU verifier (`reproduce.py`), and figure regeneration script (`generate_figures.py`) for real-time **dynamical geometry** on the Platonic sphere ($dK/dt \neq 0$, strictly causal $O(T D^2)$ sequence physics, and zero-NN D-optimal active anchor selection via `LivingPlatonicManifold`).

- **Manuscript (`v1.0.2`):** [`MANUSCRIPT.md`](MANUSCRIPT.md)
- **Publication Figures (`300 DPI PNG + vector SVG`):**
  - `figures/fig1_living_world_frozen_bath_vs_eigh.{png,svg}` — Living-World Updating ($dK/dt \neq 0$) Behind Frozen Procrustes $R_0$: 5-seed streaming `30% → 100%` ablation (`results_adiabatic_ablation_5seed.json`) & Regime B `K_wk → K_wd` homotopy (`results_adiabatic_gauge_tracking_5llm.json`)
  - `figures/fig2_causal_huber_sherman_morrison_limit.{png,svg}` — Strictly Causal Sequence Physics: Large-ridge Huber Sherman–Morrison $\to$ Quadratic Nematic limit & honest single-thread wall-clock comparison (`results_causal_sherman_morrison_burg.json`)
  - `figures/fig3_active_anchor_doptimal_and_logdet.{png,svg}` — Zero-NN D-Optimal Active Anchor Selection Across 5 Real LLMs (`N ∈ {16, 32, 64, 128, 256}`) & Subset Log-Det Volume Alignment (`Spearman ρ = 0.9597` at `N = 64`, `results_living_manifold_surprise_5llm.json`)
- **Reusable Python Library:** `project-89/platonic-manifolds` (`zero_nn v0.4.0`, pure NumPy + SciPy: `LivingPlatonicManifold`, `causal_sherman_morrison_resolvent_force`, `causal_sherman_morrison_rollout`, `causal_prefix_nematic_force`, `select_max_surprise_subset`, `ratio_margin_score`, `scale_invariant_sep_ratio`)
- **Lean 4 Formal Verification Spine (`2,407` unified nodes, `0 sorry`):** `project-89/Foundation` (**`main @ 1a48860a9`**, module merge `307a84a17`, `gen_views OK — 2407 nodes`, `foundationctl check PASS`), featuring `CausalBurgShermanMorrison.lean` (`19` theorems: `1 .rooted` + `18 .mathematics`, 3-round Fable 5.2 AI model-audit record; not human peer review) and `ScaleInvariantActiveProbingLaws.lean` (Module 17, `11` theorems).
- **Companion Papers:**
  - `../00_platonic_rotation/` — Constructive orthogonal rotations across 7 text embedders
  - `../01_zero_nn_platonic_manifold/` — Paper 1: Static equilibrium unification, 5-LLM Pareto plateau, and live 5-LLM causal steering
  - `../02_3d_molecular_resonance/` — Paper 2: Clean-room $E(3)$-invariant 3D molecular electron-density & electrostatic resonance

## Quick CPU Verification (`< 3 seconds`, zero GPU, pure NumPy + SciPy)

```bash
PYTHONPATH=../.. python reproduce.py
```

Verifies all dynamical mathematical invariants live via `zero_nn v0.4.0` AND audits all 5 frozen dynamics JSON artifacts archived in `../../results/` (pinned 12-hex SHA-256 prefixes + exact headline numerical assertions; pass `--allow-missing-artifacts` only when running outside a full repository checkout):
1. **Sherman–Morrison Precision, Loewner Contraction & Matrix Determinant Lemma Telescoping:** Exact dense inverse match (`< 1e-12`), posterior vector identity $P_{t+1} z_t = u_t / (1 + q_t)$ (`< 1e-13`), multi-probe Loewner contraction, and telescoping error `< 1e-12`.
2. **Resolvent $\equiv$ Huber-Nematic Spherical Tangent Duality & Large-Ridge Limit (Live Library Force):** Directly asserts that `causal_sherman_morrison_resolvent_force(..., mode="huber")` matches exact tangent-projected $-\frac{\gamma_{\text{eff}}}{t+1}\varepsilon_0 \Pi_{T_{z_t}}(G_{\le t}(G_{\le t}+\varepsilon_0 I)^{-1} z_t)$ across $\varepsilon_0 \in \{0.5, 20, 240\}$ (`< 1e-10`) AND converges directly to `causal_prefix_nematic_force` at $\varepsilon_0 = 10^6$ (`< 1e-4`).
3. **Gate 0 Strict Causality (`0.0e+00`) & Anti-Collapse Stabilization:** Zero future leakage across FP64 & FP32 (`burg`, `huber`, and running-sum `causal_prefix_nematic_force`) plus depth PR stabilization.
4. **`LivingPlatonicManifold` Streaming, Active Selection & Scale-Invariant Probing:** Exact `0.0` anchor drift and `0.0` batch-composition inter-query drift across all 3 streaming modes (`frozen_resolvent`, `frozen_burg_ode`, `frozen_nematic_ode`), FP64 `verify_precision_invariants` (`< 1e-12`), synthetic orthogonal-subspace OOD separation routed directly through `LivingPlatonicManifold.score_surprise(..., use_initial_precision=True)`, greedy D-optimal cluster coverage (`select_max_surprise_subset` verified against dense Cholesky log-det), and positive scale invariance of `ratio_margin_score` & `scale_invariant_sep_ratio` (`< 1e-14`).
5. **Pinned Frozen Dynamics JSON Audit (`5/5`):** 12-hex SHA-256 prefix locks + exact headline assertions on `results_online_insertion_bench.json`, `results_adiabatic_ablation_5seed.json`, `results_adiabatic_gauge_tracking_5llm.json`, `results_causal_sherman_morrison_burg.json`, and `results_living_manifold_surprise_5llm.json`.

## Regenerating Figures

```bash
python generate_figures.py
```

All three figures load their plotted series, error bars, and numerical callout values directly from `../../results/*.json` using strictly relative repository paths.
