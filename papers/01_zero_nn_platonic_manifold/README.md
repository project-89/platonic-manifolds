# Paper 1 (`v2.1.0`): The Analytical Shape of Shared Representations

> **Evidence tier:** `PROVEN (Lean 4)` + `PRELIMINARY / EXPLORATORY` (AI-assisted model-audit records, not independent human peer review).

Focused, zero-chemistry arXiv preprint (`v2.1.0`), 3 publication-grade 300-DPI figures (`PNG` + `SVG`), 1-command CPU verifier (`reproduce.py`), and figure generator (`generate_figures.py`) for the core static Zero-NN Platonic Manifold program.

- **Manuscript (`v2.1.0`):** [`MANUSCRIPT.md`](MANUSCRIPT.md)
- **Publication Figures (`300 DPI PNG + vector SVG`):**
  - `figures/fig1_pareto_spectral_unification.{png,svg}` — Continuous 5-LLM Pareto Convergence & Five-Family Val-Selected `test-388` Plateau
  - `figures/fig2_e6_v4_live_5llm_steering.{png,svg}` — `E6 v4` Live 5-LLM Causal Steering Across Analytical Solvers & Per-LLM Confirmatory Replication
  - `figures/fig3_e7b_symmetry_and_waterfilling.{png,svg}` — `E7b` $O(d)$ / $S_K$ Symmetry-Breaking Curve & Synthetic `N=120` Full-Spectrahedron Water-Filling Phase Transition vs. Full-Rank Cures
- **Reusable Python Library:** `project-89/platonic-manifolds` (`zero_nn v0.4.0`, pure NumPy + SciPy)
- **Lean 4 Formal Verification Spine (`2,407` unified nodes, `0 sorry`):** `project-89/Foundation` (**`main @ 1a48860a9`**, module commit `307a84a17`, `gen_views OK — 2407 nodes`, `foundationctl check PASS`), including `ZeroNNFrontierTheorems.lean` (`26` thms), `SpectralLoheNystromDuality.lean` (`38` thms), `OutOfSampleSpectralTransferLaws.lean` (`8` thms), `IsotropySNRTradeoffLaws.lean` (`5` thms), and the single-step transformer geometry modules (`NormalizedResidualRetraction`, `GeneralizedDirectedLoheField`, `NormalizationFlowObstruction`).
- **Companion Papers:**
  - `../00_platonic_rotation/` — Constructive orthogonal rotations across 7 text embedders (`99.3%` Gemini $\leftrightarrow$ OpenAI)
  - `../02_3d_molecular_resonance/` — Cross-modal 2D/3D molecular fields (`E7c` live 5-LLM steering and `R3D v0–v3.2` spectral-duality validation)
  - `../03_living_platonic_dynamics/` — Real-time living-world updating ($dK/dt \neq 0$) behind frozen Procrustes $R_0$, causal $O(TD^2)$ Sherman–Morrison sequence physics (`CausalBurgShermanMorrison.lean`), and the `LivingPlatonicManifold` engine

## Quick CPU Verification (`< 4 seconds`, typically `~0.05 s`; zero GPU, pure NumPy + SciPy)

```bash
PYTHONPATH=../.. python reproduce.py
```

Verifies Paper 1's 4 static analytical invariants live via `zero_nn v0.4.0` AND enforces pinned SHA-256 prefixes + exact headline assertions on Paper 1's 3 frozen 5-LLM benchmark JSONs in `../../results/` (pass `--allow-missing-artifacts` only outside a full repository checkout):
1. **InfoNCE 2nd-Order Moment Expansion $\equiv$ Nematic Lohe:** `|LHS − RHS| < 1e-14` across $\beta \in \{0.5, 1, 2, 5\}$.
2. **Spectral Water-Filling, Fiedler Threshold & Strictly Full-Rank Cures:** Exact `K₂` Fiedler threshold ($\mu_F = 2$), `C₄(2, 1)` active rank `2` & `PR = 8/5` via `water_filling_diagnostics`, Burg Log-Det Lohe Lyapunov descent (`ΔE < 0`), and strictly positive minimum covariance eigenvalues for Burg, Resolvent, and Heat Kernel.
3. **Jordan–Wielandt Directed Product-Sphere PR Boost:** Unit-sphere norms (`< 1e-14`), strict asymmetry boost over the harmonic-mean lower bound, and exact zero gain (`< 1e-12`) for symmetric $M$.
4. **Rigid Orthogonal Procrustes $O(D)$ Recovery:** Exact orthogonality (`< 1e-13`) and held-out alignment `cos > 0.999999`.
5. **Frozen 5-LLM JSON Provenance Audit:** Pinned SHA-256 prefixes and exact headline assertions across `results_analytical_theory_suite.json`, `results_boltzmann_nematic_pareto.json`, and `results_pareto_burg_resolvent_5llm.json`.

## Regenerating Figures

```bash
python generate_figures.py
```

Figure 1 loads strictly from `../../results/*.json`, Figure 2 reads the `E6 v4` tables from `MANUSCRIPT.md` §5.1 (plotting matched `n=438` and `n=384` per-LLM bars), Figure 3A parses the `E7b` curve directly from `../../audits/FINDINGS_E7.md`, and Figure 3B illustrates the exact full-spectrahedron water-filling phase transition and full-rank cures on a synthetic 5-cluster graph (`N=120`, seed `7`), cross-checked against `zero_nn.solve_nystrom`.
