# Paper 4 (`v1.0.1`): Coherence Capital and Non-Abelian Procrustes Gauge Transport on a 50,257-Token English Atlas

> **Evidence tier:** `PROVEN (Lean 4)` + `PRELIMINARY / EXPLORATORY` (AI-assisted model-audit records, not independent human peer review).

Publication-grade arXiv preprint (`v1.0.1`, integrating AI-assisted model-audit records (`PASS: 0 P0, 0 P1`; not independent human peer review; empirical results `PRELIMINARY / EXPLORATORY`) for suites `CONV-011`, `CONV-012`, `CONV-013`, and `CONV-014` Tracks A & B), 4 publication-grade 300-DPI figures (`PNG` + vector `SVG`), 1-command CPU verifier (`reproduce.py`), and figure regeneration script (`generate_figures.py`) for **scale-invariant Coherence Capital geometry** ($C_p(Z) = I_\phi(Z)\cdot \mathrm{PR}(Z)^p$), **analytical Orthogonal Procrustes gauge transport** ($R_w \in O(d)$), **exact 50,257-token Fiber-Bundle hybrid language modeling**, and **compositional algebra closure** — with zero neural networks, zero backpropagation, zero SGD, and zero LLM supervision.

- **Manuscript (`v1.0.1`):** [`MANUSCRIPT.md`](MANUSCRIPT.md)
- **Publication Figures (`300 DPI PNG + vector SVG`):**
  - `figures/fig1_coherence_capital_scale_invariance_50k.{png,svg}` — Panel A: $10^6\times$ coupling scale invariance and $p = 0.5$ self-tuning vs. fixed-$\gamma$ Lohe collapse on the 5-LLM world graph (`results_coherence_capital_lohe_5llm.json`). Panel B: Full 50,257-word English atlas held-out `GPT-2 wte` Top-1 / Top-10 retrieval and zero-drift inductive insertion of 500 masked words (`results_coherence_capital_50k_wikitext.json`).
  - `figures/fig2_organ4_procrustes_50k_lm_and_relax.{png,svg}` — Panel A: Full 50,257-token WikiText-103 20-chunk perplexity across all 11 continuous arms vs. exact symbolic count baselines (`185.94` KN2 / `107.86` KN-3 `d = 0.75`). Panel B: Unanimous `20/20` article-disjoint per-chunk paired NLL reductions and spherical nematic relaxation gradient-norm collapse (`0.2282 -> 0.0016`) (`results_organ4_procrustes_50k.json`).
  - `figures/fig3_r_super_npd_and_honest_english_tradeoff.{png,svg}` — Panel A: Pillar 1 fresh unseen seeds (`42711..42730`) zero-shot Depth-2/3 `R_super` associative NPD folding vs. `span_del_with_z`, `flat_unfolded`, and fixed-basis `abelian_commuting_signed` (annotated with Claude Fable 5.2 Round-2's `93.43%` commuting $SO(2)^{24}$ witness on seeds `42611..42630`, found with generator knowledge + gradient search). Panel B: Pillar 3 honest retrieval-vs-shift-removed-order trade-off across all 8 composers on the 33-article post-1202 holdout (`GPT-2 L12` and `Qwen2.5-1.5B L14`) (`results_organ4_procrustes_50k.json`).
  - `figures/fig4_fiber_bundle_50k_and_compositional_closure.{png,svg}` — Panel A1–A2: Track A 50K WikiText-103 Tier-1 standalone (`614.41 → 518.43 → 504.24` PPL; `-5.29` renorm/re-$\beta$ + `-8.90` relax) and Tier-2 exact 50,257-way Gibbs hybrids (`MKN-3 99.47 → 85.82`; non-std 4-gram `85.65` / post-hoc true recursive `MKN-4 82.14 → 76.51` PPL) (`results_fiber_bundle_50k_lm.json`). Panel B1–B2: Track B Part B1 DOF-matched non-commutativity closure (`100% / 99.87%` closed-form $O(4)^4$ vs. exact `50.0% / 16.67% / 50.0%` omniscient Adam commuting oracles within token-tied linear recurrences) and Part B2-(ii) zero-shot Depth-2 intrinsic zero-LLM role-binding on real 50K embeddings (`30.0%` vs. `10.0%–12.5%`) (`results_track_b_compositional_algebra.json`).
- **Reusable Python Library:** `project-89/platonic-manifolds` (`zero_nn v0.5.0`, pure NumPy + SciPy: `coherence_capital.py`, `sparse_coherence_capital.py`, `procrustes_gauge.py`, `fiber_bundle_lm.py`)
- **Lean 4 Formal Verification Spine:** `project-89/Foundation`
  - `Foundation/Rung0_Substrate/CoherenceCapitalPlatonicLohe.lean` (`19` theorems: `2 .rooted` + `17 .mathematics`, `Foundation main @ f24a8f7b4`, `2,431` unified nodes, `0 sorry`, standard axioms only, 2-round Fable 5.2 AI model-audit record (not human peer review), receipt in `../../audits/lean4_coherence_capital_lohe_verification.txt`)
  - `Foundation/Rung0_Substrate/ChiralStrategyAndGaugeComposition.lean` (Wave 12 Theorems 4, 5, and 6 on `Foundation main @ 0ac350751`, `2,551` nodes cited from upstream `CONV-013`, not independently built/receipted in this repo)
- **Companion Papers:**
  - `../00_platonic_rotation/` — Constructive orthogonal rotations across 7 text embedders
  - `../01_zero_nn_platonic_manifold/` — Paper 1: Static equilibrium unification, 5-LLM Pareto plateau, and live 5-LLM causal steering
  - `../02_3d_molecular_resonance/` — Paper 2: Clean-room $E(3)$-invariant 3D molecular electron-density & electrostatic resonance
  - `../03_living_platonic_dynamics/` — Paper 3: Living-world updating ($dK/dt \neq 0$), causal Sherman–Morrison precision geometry, and D-optimal active anchor selection

## Quick CPU Verification (`< 1 second`, zero GPU, pure NumPy + SciPy)

```bash
PYTHONPATH=../.. python reproduce.py
```

Verifies all six analytical invariants live via `zero_nn v0.5.0` AND audits pinned 12-hex SHA-256 prefixes and exact headline values across all 7 frozen audited JSON receipts archived in `../../results/` (`CONV-011`–`CONV-014`; pass `--allow-missing-artifacts` only when running standalone outside a full repository checkout):

1. **Literal Coherence Capital $C_p = I_\phi \cdot \mathrm{PR}^p$ Scale Invariance ($10^6\times$), Virial Identity & Exact $p = 1/2$ Nyström Self-Tuning Fixed Point**
2. **Sparse Directed Jordan–Wielandt Coherence Capital Ascent & Bit-Exact Zero-Drift Online Insertion**
3. **Orthogonal Procrustes $O(d)$ Polar Optimality vs. Abelian $SO(2)^{d/2}$, Signed Commuting ($\det = -1$) & Ridge**
4. **Wave 12 Theorem 5a `R_super` Associative Folding Identity (`< 1e-14`)**
5. **Backtracking Spherical Nematic Relaxation Monotonic Energy Decrease & Gradient Collapse**
6. **Fiber-Bundle LM (`zero_nn.fiber_bundle_lm`) `0.0e+00` Causality & Article Reset, Exact `< 1e-14` Float64 Chen–Goodman `MKN-3` / Non-Standard `4-gram→MKN-3` & Canonical Boltzmann–Gibbs Normalization**
7. **Pinned Frozen Audited JSON Receipt Audit (`7/7`):** 12-hex SHA-256 prefix locks + exact headline numerical assertions on `results_coherence_capital_lohe_5llm.json`, `results_coherence_capital_50k_wikitext.json`, `val_calibration_organ4_procrustes_50k.json`, `results_organ4_procrustes_50k.json`, `val_calibration_fiber_bundle_50k.json`, `results_fiber_bundle_50k_lm.json`, and `results_track_b_compositional_algebra.json`.

## Regenerating Figures

```bash
python generate_figures.py
```

All four figures load all plotted series, error bars, and primary numerical callouts directly from `../../results/*.json` using strictly relative repository paths, alongside a small explicitly declared set of `POSTHOC_AUDIT_*` reference constants sourced from the archived AI model-audit reports (`../../audits/`; not independent human peer review).
