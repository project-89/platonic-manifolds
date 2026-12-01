# Platonic Manifolds — Program Status, Geometric Intelligence Transfer & Roadmap (`2026-12-01`)

> **Core Philosophy:** *No AI, No Neural Networks, All Physics, Math, and Geometry.* Pretrained neural models approximate pre-existing analytical geometric equilibria (the Platonic manifold and non-Abelian gauge transport operators). This repository extracts, formalizes, and executes that natural geometry directly via pure linear algebra and coherence physics.

---

## 1. Where We Stand Right Now (`2026-12-01`)

All active `platonic-manifolds` development, library code, experiment scripts, frozen results, adversarial audits, and publication preprints now live **100% standalone inside `coherence-lattice/platonic-manifolds/`** (with zero runtime dependence on legacy `wayfaring/`).

| Dimension | Current State | Verification |
|---|---|---|
| **Core Library (`zero_nn`)** | **`v0.10.0`** (`15` pure-NumPy/SciPy modules) | **`70 / 70` `pytest` PASS** (`< 2 s` CPU, zero ML/NN dependencies) |
| **Research Papers (`papers/`)** | **`6` focused preprints (`00`–`05`)** | Papers `01`, `03`, `04`, `05` have `< 0.2 s` CPU `reproduce.py` suites + independent R2–R4 audits (**Paper 5 `v1.0.0` R2 `PASS: 0 P0 / 0 P1 / 0 P2`**) |
| **Unified Experiments (`experiments/`)** | **`9` unified suites (`94` scripts, `16` pre-registrations)** | All `8` legacy `wayfaring/` suites cleanly migrated + `EXP-NEXT-15` built natively here (`0` path leaks, `94/94` syntax PASS) |
| **Latest Frontier Run (`CONV-021` / `EXP-NEXT-15`)** | **Cross-Company Black-Box Harvesting (`Alibaba` + `Microsoft` + `Google`)** | **`9 / 12` Holm-3 PASS**, `16 / 16` mandatory audits, `8 / 8` SHA-256 locks, Pre-Run R2 `PASS` + **Cold Post-Run R3 `PASS (0 P0 / 0 P1 / 0 P2)`**, plus **`73.33%` Cross-Company Rival-Operator Cancellation** discovery |
| **Formal Proof Spine (`../foundation/`)** | **`2,604` unified Lean 4 nodes (`0 sorry`)** | Waves 12, 14, 16-C, 17-B + Modules 25/26 (`GaugeCoherenceCapitalAndMetriplecticDynamics.lean` & `UnifiedGaugeMetriplecticAscent.lean`) |
| **Standalone Environment** | Local gitignored `.venv/` (`Python 3.11`, `platonic-manifolds[dev]`, `matplotlib`, `mlx-lm`) | Fully self-contained inside `coherence-lattice/platonic-manifolds/` |

---

## 2. Zooming Out: Can We Do Pure Geometric Intelligence Transfer From Black-Box LLMs?

**Short answer: Yes — it is already working on structured non-Abelian reasoning, and multi-company pooling makes it strictly stronger than every individual 4B black-box LLM we observed.**

### What Is Already Proven & Empirically Measured
1. **Zero-Weight, Zero-Backprop Geometric Distillation (`~60 KB` Beats `4B`-Parameter LLMs):**
   - Observing only raw text outputs (`1` deterministic `temp = 0` draw per prompt, zero weights, zero logits, zero ground-truth labels), `zero_nn` extracts the underlying **static semantic manifold (`Base`)** via Coherence Capital ($C_p = I_\phi \cdot \mathrm{PR}^p$) and the **non-Abelian rotation operators (`Fiber`)** via Polar Procrustes ($R_m \in O(d)$).
   - In `EXP-NEXT-15`, a **`59.81 KB`** pure-physics bundle (`harvested_winner_mosaic`, `62.78%` held-out accuracy across $S_3$, $\mathrm{Aff}(\mathbb{Z}/13\mathbb{Z})$, and $D_4$) decisively beat **all three ~4B neural LLMs** on fair 6-choice parity: `Alibaba Qwen3-4B` (`44.63%`, `+18.15 pp`), `Google Gemma-3-4B` (`34.35%`, `+28.43 pp`), and `Microsoft Phi-4-mini` (`28.43%`, `+34.35 pp`, `p_holm = 8.35e-04`).
2. **Cross-Company Rival-Operator Cancellation (`73.33%` Super-Harvesting Discovery):**
   - `EXP-NEXT-15`'s biggest discovery came from our honest `H3c` refutation: when two competing companies' LLMs both err on the same step, **`76.6%` (`111/145`) of $S_3$ errors and `57.3%` (`71/124`) of $D_4$ errors are different wrong answers**.
   - Pooling transition geometry equally across Alibaba + Microsoft + Google lets company-specific hallucination biases ("rival operators") destructively cancel while the shared true group action $R^\star$ constructively reinforces — lifting held-out accuracy to **`73.33%`** (`D1 = 51.67%`, `D2 = 100.0%`, `D3 = 68.33%`: **`+17.8` to `+27.2 pp`** above every single-company Zero-NN and **`+28.7` to `+44.9 pp`** above every raw 4B LLM!).
3. **Blind Zero-Label Diagnostics & `1/3`-Budget Active Query Routing:**
   - Without ever seeing an answer key, closed-loop holonomy ("do round-trips return home?") and single-pass algebraic equivariance separate true step errors across **all three companies simultaneously (`20/20` folds each)**: `Qwen3-4B` (`53.4% vs 7.3%`), `Phi-4-mini` (`60.1% vs 0.0%` — `0` errors in `310` consistent steps), and `Gemma-3-4B` (`51.4% vs 3.2%`).
   - Under tight query budgets (`270` total calls = `1/3` the `810`-call pool), Coherence-Routed Multi-Model Fisher (`select_multimodel_precision_fisher_schedule`) routes `0` active calls to dominated `Phi-4-mini` and matches the full `810`-call mosaic (`62.78%`, `+14.1 pp` over uniform random, `+18.3 pp` over unweighted D-Opt).
4. **Zero-Backprop Raw-Prose Operator Discovery & Exact Long-Context Stability:**
   - Using the frozen `50,257`-word Coherence Capital English atlas (`CC_dirJW_p0.5`), pure physics separates non-Abelian English action clauses from `90%`-jittered background narrative fillers at **`min F1 = 1.0000`** (`35.1×` / `30.6×` displacement gap, `0` false positives) and achieves **`400 / 400 = 100.0%`** exact tracking over unseen paraphrased `512–1,024`-clause stories across 16 novel scenes with exact **`0.0` base drift**.
5. **Direct Native Plug-In Compatibility (`Zero-NN`, `Living Mind`, `FoldCore`):**
   - Every harvested organ lives in the exact same `Base ⊕ O(d) Fiber` product-bundle geometry proved in Lean 4 Waves 14–17 and Modules 25–26, meaning harvested black-box operators plug straight into our native physics architectures with zero neural retraining.

### Honest Scientific Boundaries (What Is NOT Solved Yet)
1. **Closed Finite Algebras vs. Open-World Fuzzy Reasoning:** Current geometric harvesting is verified on closed finite non-Abelian reasoning groups ($S_3$, $D_4$, $\mathrm{Aff}(\mathbb{Z}/13\mathbb{Z})$, $\mathbb{Z}/31\mathbb{Z}$), controlled paraphrased long-context stories, and static `50K`-word English / WikiText-103 hybrid LMs. Harvesting open-ended multi-hop general prose, unconstrained code synthesis, or continuous open-vocabulary world dynamics remains the open frontier.
2. **Single-Donor Systematic Bias (`η = 1/2` Cliff):** Wave 17-B proves that when a single donor commits a *consistent* wrong rule more than `50%` of the time (e.g., `Gemma-3-4B`'s broken `flip_v` reflection on $D_4$), single-donor Polar Procrustes snaps to the rival operator. Multi-company pooling breaks single-company systematic traps, provided errors remain decorrelated across companies.
3. **Generative Readout Bridge:** Decoding harvested internal states onto a known candidate set or `50,257`-token atlas works cleanly; generating fluent unconstrained natural-language explanations directly from an internal `Base ⊕ Fiber` state without a neural decoder requires closing the bridge to `Organ 4` / `Living Mind` continuous-curve language generation.

---

## 3. Exact Ordered Roadmap — What Is Next

### Priority 1 — `EXP-NEXT-16` (`CONV-022`): Soft Cross-Company Pooling & Noisy Multi-Model Prose Discovery
- **Goal 1 (Unifying `EXP-NEXT-15`'s Phase Duality):** Test **soft sub-linear / linear cross-company precision pooling** (`power ∈ {0.5, 1.0}` + catastrophic-donor coherence gate) against equal pooling (`power = 0`), sharp weighting (`power = 4`), and winner-take-all — including an explicit **adversarial / garbage-donor injection stress test** (e.g., adding a 4th broken/random donor alongside Alibaba + Microsoft + Google) to verify that soft-gated pooling **preserves `73%+` Cross-Company Rival-Operator Cancellation** while automatically rejecting poisoned donors where raw equal pooling degrades.
- **Goal 2 (Scaling Raw-Prose Operator Discovery):** Move Family 1 from synthetic jittered action templates to **real black-box LLM multi-step prose narratives** containing naturalistic distractors, noisy phrasing, and cross-company paraphrased actions — extracting clean `I_base ⊕ Q_fiber` operators with zero backprop and zero clause labels.

### Priority 2 — Lean 4 Formalization & Paper 6
- **Lean 4 (`Foundation`):** Formalize the **Cross-Company Rival-Operator Cancellation Theorem** extending Wave 17-B Thm 4b1/4b2: proving exact orthogonal-Procrustes recovery thresholds when $K$ independent donors share true operator $R^\star$ with per-donor error rates $\eta_k$ and cross-donor wrong-operator overlap $\rho_{ij} < 1$ (showing that multi-donor cancellation rescues recovery even when individual donors approach or breach the single-donor $\eta = 1/2$ cliff!).
- **Paper 6 (`papers/06_cross_company_geometric_harvesting/`):** Publication preprint unifying `EXP-NEXT-15` + `EXP-NEXT-16` + the new Lean 4 Cross-Company Cancellation theorem.

### Priority 3 — Closing the Loop Into the Living Mind (`Foundation` × `platonic-manifolds`) — **PILOT VERIFIED (`stage_s3_living_mind_transplant/`)!**
- **First Surgical Organ Transplant Pilot Completed (`results/stage_s3_living_mind_transplant_pilot.json`, `34.98 s` CPU64, `zero_ml_imports = True`, strictly read-only import of `d433_body.py`):** Docked our cross-company `EXP-NEXT-15` `O(24) ↪ SO(64)` harvested reasoning organs + `CC_dirJW_p0.5` raw-prose filler gate directly into `Foundation`'s calibrated **`LivingMindS2Body`** (`d433`) coupled-oscillator core:
  - **Live `C0` ODE Recall (`180` held-out test problems, `100.0%` single-lit, `cos = 1.0000`, `det_err <= 1.0e-14`):** `73.33%` (3-company pool) / `62.78%` (winner mosaic) strictly inside live zero-`argmax` coupled-oscillator dynamics — beating all three 4B neural LLMs (`+28.7` to `+44.9 pp`, `p <= 1.91e-05`) and Abelian/Shuffled controls (`18.3%`/`26.7%`).
  - **Live Interrupted Cross-Domain Multitasking (`60` episodes + `600` episodic distractors, ZERO Python stack):** `75.0%` outer resumed vs. `15.0%` no-push ablation (`+60.0 pp`, `18/2/0`, `p = 7.63e-06`), `73.3%` interrupting-domain accuracy, `min pop_outer C0 restore cos = 1.00000`, and `100.0%` 10-distractor survival.
  - **Curing `d433` `Probe C`'s Pre-Parsed Harness Gap (`100` unseen paraphrased `512–1,024`-clause English stories):** **`100.0%`** (`min F1 = 1.0000`, `75,663` native `R_bg = I` filler steps) vs. `20.0%` Ungated / `23.0%` Abelian (`10/0/0`).
  - **`R3` Mid-Thought Persistent Reboot (`20` folds, `644.68 KB` raw bytes, zero `pickle`):** `0.0e+00` state diff and `0.0e+00` post-pop readout diff!
- **Next Living Mind Integration Step:** Promote this pilot into a formal pre-registered confirmatory study (adding `Organ 4` natural-language Mouth readout + multi-sector continuous routing + `geometry-of-consciousness` before/after battery).

### Priority 4 — Open-World Continuous-Lie-Group & Multi-Hop Relational Extraction
- Generalize Polar Procrustes harvesting from discrete finite groups to **continuous Lie-group trajectories ($SO(d) / SU(2)^K$)** and **open-vocabulary relational chains** (bridging symbolic group actions with continuous semantic transport on the `50,257`-token Coherence Capital atlas).

---

## 4. Standalone Quickstart (Zero `wayfaring/` Dependency)

Run everything directly inside `coherence-lattice/platonic-manifolds/`:

```bash
cd /path/to/coherence-lattice/platonic-manifolds
source .venv/bin/activate          # or create via: uv venv .venv --python 3.11 && uv pip install -e ".[dev]" matplotlib mlx-lm
pytest -q                          # 70/70 unit & invariant tests (< 2 s CPU)
python papers/01_zero_nn_platonic_manifold/reproduce.py
python papers/03_living_platonic_dynamics/reproduce.py
python papers/04_coherence_capital_gauge_atlas/reproduce.py
python papers/05_geometric_extraction_gauge_capital/reproduce.py
```
