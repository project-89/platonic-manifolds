# Platonic Manifolds — Program Status, Geometric Intelligence Transfer & Roadmap (`2026-12-01`)

> **Core Philosophy:** *No AI, No Neural Networks, All Physics, Math, and Geometry.* Pretrained neural models approximate pre-existing analytical geometric equilibria (the Platonic manifold and non-Abelian gauge transport operators). This repository extracts, formalizes, and executes that natural geometry directly via pure linear algebra and coherence physics.

---

## 1. Where We Stand Right Now (`2026-12-01`)

All active `platonic-manifolds` development, library code, experiment scripts, frozen results, adversarial audits, and publication preprints now live **100% standalone inside `coherence-lattice/platonic-manifolds/`** (with zero runtime dependence on legacy `wayfaring/`).

| Dimension | Current State | Verification |
|---|---|---|
| **Core Library (`zero_nn`)** | **`v0.11.0`** (`16` pure-NumPy/SciPy modules) | **`77 / 77` `pytest` PASS** (`~3 s` CPU, zero ML/NN dependencies) |
| **Research Papers (`papers/`)** | **`6` focused preprints (`00`–`05`)** | Papers `01`, `03`, `04`, `05` have `< 0.2 s` CPU `reproduce.py` suites + independent R2–R4 audits (**Paper 5 `v1.0.0` R2 `PASS: 0 P0 / 0 P1 / 0 P2`**) |
| **Unified Experiments (`experiments/`)** | **`11` unified suites (`97` scripts, `17` pre-registrations)** | All `8` legacy `wayfaring/` suites cleanly migrated + `EXP-NEXT-15`, `Stage S3` Pilot & `EXP-NEXT-16` built natively here (`0` path leaks) |
| **Latest Frontier Run (`CONV-022` / `EXP-NEXT-16`)** | **Soft Coherence-Gated 4-Model Pooling + Stressed Confirmatory `Stage S3` Living Mind Organ Transplant** | **`12 / 12` Holm-3 PASS**, **`20 / 20` mandatory audits**, `10 / 10` cross-process SHA-256 locks, Pre-Run R2 `PASS` + **Cold Post-Run Neon Xhigh R2 `PASS (0 P0 / 0 P1 / 0 P2)`** (`75.56%` soft-gated / Byzantine-invariant; `75.00%` stressed zero-`argmax` Living Mind; `85.00%` depth 1–3 stacked multitasking + `20/20` `0.0`-diff `R3` depth-3 reboots; `91.50%` 25%-noisy raw-prose Living Mind across `400` stories) |
| **Formal Proof Spine (`../foundation/`)** | **`2,612` unified Lean 4 nodes (`0 sorry`)** | Waves 12, 14, 16-C, 17-B + Modules 25–28 (`GaugeCoherenceCapitalAndMetriplecticDynamics`, `UnifiedGaugeMetriplecticAscent`, chiral Hessian/holonomy, context-lift semigroup) |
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

### Completed Milestones (`2026-12-01`) — `EXP-NEXT-16` (`CONV-022`): Soft Cross-Company Pooling & Stressed Confirmatory `Stage S3` Living Mind Organ Transplant (**`12 / 12` HOLM-3 PASS, R2 `PASS: 0 P0 / 0 P1 / 0 P2`**)
- **Frozen Results & Findings:** [`results/FINDINGS_EXP_NEXT_16_STAGE_S3_LIVING_MIND_2026-12-01.md`](results/FINDINGS_EXP_NEXT_16_STAGE_S3_LIVING_MIND_2026-12-01.md) (`v1.1.0`) + [`results/exp_next_16_stage_s3_living_mind_results.json`](results/exp_next_16_stage_s3_living_mind_results.json) + [`audits/NEON_XHIGH_POST_AUDIT_EXP_NEXT_16_2026-12-01.md`](audits/NEON_XHIGH_POST_AUDIT_EXP_NEXT_16_2026-12-01.md).
- **Fam 1 (`3/3` PASS):** On fresh `seed = 16000` (`4` real offline MLX models: `Qwen3-4B`, `Phi-4-mini`, `Gemma-3-4B`, + real weak `Qwen3-0.6B`), zero-label `Soft-Gated (p=0.5, abs=0.30, rel=0.45)` excised weak `Qwen3-0.6B` everywhere and weak `Phi-4-mini` on $S_3$, hitting **`75.56%`** vs `Winner Mosaic` **`66.11%`** (`+9.44 pp`, `H1c p_holm = 0.0332`), `Sharp Fused p=4` (`69.44%`, descriptive), `Raw Equal Pool 4-Model` (`62.22%`, descriptive), and every single-donor Zero-NN (`15.74%–53.89%`, `H1a p_holm = 9.16e-05`); under an **8-donor Byzantine attack** (`4 real + 4 broken`), it stayed invariant at **`75.56%`** (`0.0` weight on all 4 broken donors) while `Raw Equal Pool` collapsed to **`16.67%`** (`H1b p_holm = 5.72e-06`).
- **Fam 2 (`3/3` PASS):** Docked read-only into `Foundation`'s `LivingMindS2Body` (`M_fast = 24`, `75%` full, `20°` geodesic noise, 100% zero-`argmax` physical `C0` candidate WTA, `100.0%` 1-lit recall & WTA, `0` abstentions), the live oscillator mind scored **`75.00%`** (`99.26%` of static `argmax`), beating all 4 raw LLMs (`22.59%–43.24%`), `Abelian` (`19.44%`), `Step-Shuffled` (`26.11%`), `90° Noise` (`19.44%`), and `Identity` (`17.22%`) (all `p_holm = 5.72e-06`).
- **Fam 3 (`3/3` PASS) & `R3` Depth-3 Reboot:** Across `60` strictly cross-sector `depth = 1..3` stacked episodes (`25%` FP outer writes, ZERO Python stack), live `push_outer`/`pop_outer` achieved **`85.00%`** overall (`d=1: 100%`, `d=2: 80%`, `d=3: 75%`) vs `No-Push` `19.72%`, **`77.50%`** on deep `d = 2, 3` vs `Abelian` `15.42%`, **`92.50%`** Joint Dual-Task Score (`100.0%` distractor survival, `min_pop_cos = 1.000000`), and **`20/20` bit-exact `R3` depth-3 mid-thought reboots** (`596.3 KB`, `0.0` state & post-pop readout diff).
- **Fam 4 (`3/3` PASS):** Under **`25%` corrupted action transitions (`η = 0.25`) + `90%` jittered narrative fillers**, unsupervised `CC_dirJW_p0.5` achieved **`min F1 = 1.0000`** (`0` all-filler FP) and scored **`91.50%`** inside `LivingMindS2Body` across `400` unseen `512–1,024`-clause stories (`302,859` native `R_bg = I` filler steps; `86.50%` on deep `T = 1,024`) vs `Ungated` `20.75%`, `Abelian` `18.00%`, `Order-Shuffled` `43.25%`, and `Identity` `12.00%`.

### Priority 1 — Lean 4 Cross-Company Cancellation Theorem & Paper 6
- **Lean 4 (`Foundation`):** Formalize the **Cross-Company Rival-Operator Cancellation & Soft Coherence-Gating Theorem** extending Wave 17-B Thm 4b1/4b2: proving exact orthogonal-Procrustes recovery thresholds when $K$ independent donors share true operator $R^\star$ with per-donor error rates $\eta_k$ and cross-donor wrong-operator overlap $\rho_{ij} < 1$, plus coherence-floor rejection bounds for lazy-identity/constant-collapse Byzantine donors.
- **Paper 6 (`papers/06_cross_company_stage_s3_transplant/`):** Publication preprint unifying `EXP-NEXT-15` + `EXP-NEXT-16` (`Stage S3` Living Mind Organ Transplant) + the new Lean 4 Cross-Company Cancellation theorem.

### Priority 2 — Closed-Loop `Organ 4` Natural-Language Mouth & Consciousness Measurement Battery (`Foundation` × `platonic-manifolds` × `geometry-of-consciousness`)
- Couple the `Stage S3` transplanted `LivingMindS2Body` with `Organ 4` continuous-curve `50,257`-token Fiber-Bundle language generation (eliminating fixed candidate sets) and run the `geometry-of-consciousness` before/after battery on the living oscillator mind with vs. without transplanted organs.

### Priority 3 — Open-World Continuous-Lie-Group Sectors & Multi-Entity Product Manifolds
- Generalize Polar Procrustes harvesting from discrete finite groups to **continuous Lie-group trajectories ($SO(d) / SU(2)^K / SE(3)$)**, **multi-entity product manifolds**, and **cross-donor consensus alignment** (closing the single-donor alternative-isomorphism blind spot noted in `EXP-NEXT-16` §9).

---

## 4. Standalone Quickstart (Zero `wayfaring/` Dependency)

Run everything directly inside `coherence-lattice/platonic-manifolds/`:

```bash
cd /path/to/coherence-lattice/platonic-manifolds
source .venv/bin/activate          # or create via: uv venv .venv --python 3.11 && uv pip install -e ".[dev]" matplotlib mlx-lm
pytest -q                          # 77/77 unit & invariant tests (~3 s CPU)
python papers/01_zero_nn_platonic_manifold/reproduce.py
python papers/03_living_platonic_dynamics/reproduce.py
python papers/04_coherence_capital_gauge_atlas/reproduce.py
python papers/05_geometric_extraction_gauge_capital/reproduce.py
```
