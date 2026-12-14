# Paper 09 — Brain-to-Language Decoding Without Neural Networks: What Closed-Form Geometry Recovers, and Where It Stops

**Status:** Preprint Draft (`v0.4.0` · R1/R2 Cold-Audited & Narrative/Visual Overhaul · 5 Receipt-Driven Publication Figures Embedded; held from public portal pending owner release)  
**Author:** Michael Sharpe (Project 89 / Coherence Lattice)  
**Date:** December 14, 2026  
**Lean 4 Formal Spine:** `project-89/Foundation` (9 Rung-0 BCI/Brain-Language modules covering Edges 1–27: 103 named `theorem` declarations / 170 total public `theorem`/`lemma` declarations, `0 sorry`, `0` custom axioms, `#print axioms` $\subseteq$ `[propext, Classical.choice, Quot.sound]`)  
**Retained Experiment & Audit Archive:** [`../../experiments/zero_nn_eeg_manifold/`](../../experiments/zero_nn_eeg_manifold/) (`Pilots A–L2` + `K6–K10c`, 40 completed independent Cold Adversarial Audit reports across 44 `.md` files [excluding 3 briefs and 1 self-declared incomplete early log], including R1 & R2 audits of Paper 09 by Claude Opus 5.5 and R1 & R2 audits of Pilot K10c + Muse Studio by Codex GPT-6.3 Astra; 102.8 KB zero-Muse-leak prior `prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`; and hardened Phase 4 exploratory `muse_studio/`)

---

## Summary Along the Signal-Quality Ladder

| Regime & Evidence Tier | Pinned Receipts | Main Audited Finding | Key Control, Ablation, or Boundary |
|---|---|---|---|
| **1. Intracortical Inner Speech** (`Kunz T12`, 100 sentences) · *MEASURED* | `results_pilot_i2*`, `results_pilot_k6*` | Causal online **WER 0.4619**, 20/98 novel exact, 42/100 within-1-word, zero-LLM 4-way QA **54/100** ($p = 5.59 \times 10^{-10}$) via articulatory LDA + Wave 14A PoE | Directional vs. 0.4889 base (Wilcoxon $p = 0.1048$, McNemar $p = 0.0625$); shuffled-LM control still achieves QA4 = 38/100 ($p = 0.0027$); published deep RNNs reach 0.14–0.33 WER |
| **2. Whole-Brain 3T fMRI & Zero-Label Sync** (`Tang`, 3 humans) · *MEASURED* | `results_pilot_f4c*`, `results_pilot_j1*`, `results_pilot_k3*` | Native `UTS01` **75.86% 2-way** (52.47% 4-way, $z = 12.24$); zero-label 8-story Procrustes sync **74.17%** (`UTS02`) & **66.00%** (`UTS03`) [double-rigid 71.02% / 71.99%; full-cortex 70.02% / 67.51%] | Shifted calibration negative control collapses to 51.09% (`UTS02`) / 51.18% (`UTS03`) |
| **3. Syntax-Preserving Semantic Steering** (`Edge 23`, 3 humans) · *PROVEN + MEASURED* | `results_pilot_k7*` | Freezing function words cuts external perplexity **19–30×** (1041.6 → 34.14–54.77, `max_skeleton_kl` = $2.78 \times 10^{-16}$) at **69.06%–70.51% mean (71.66%–73.24% pooled)** 2-way | Lean `Edge 23d` bounds relative to steered entropy $H(q)$, not prior PPL($p$); 2-class ablation matches 128 classes (52.32 vs. 54.77 PPL); semantic gist (`stem5_f1` 0.048 < severed 0.068) |
| **4. Passive Scalp EEG, $SO(4)$ Symmetry & 150° Drift** (`H2–L2, K6, K8–K9`) · *PROVEN + MEASURED* | `results_pilot_h2*`, `results_pilot_l1*`, `results_pilot_l2*`, `results_pilot_k6*`, `results_pilot_k8*`, `results_pilot_k9*` | Passive semantic speech = chance across 4–128ch (45%–55%); eyes open/closed transfers at **0.8801** zero-shot AUC (**0.9603** at $k = 4$); `Edge 22` $P_{LR}$-odd currents recover L/R MI **0.5039 → 0.5874** ($p_{\mathrm{Holm}} = 0.0172$); anchor-gating prevents 56 s dwell erasure and recovers 150° drift (0.9616 / 0.8451 at $k = 4$) | Parity-split ties no-gauge baseline (0.5829, $p_{\mathrm{Holm}} = 1.0$) and drops Fists/Feet (0.5598 → 0.5108); under 150° drift at $k = 2$, simpler plain centroid beats adaptive CLR (0.8861 vs. 0.8718 64ch; 0.7762 vs. 0.7695 4ch); `CausalMeanEMA` ties CLR on Muse 2 (0.9044) |
| **5. Confirm-to-Commit Loop & Portable Prior** (`K10, K10b`) · *HYBRID / MC SIMULATION, N=1 pools* | `results_pilot_k10*`, `results_pilot_k10b*` | 102.8 KB zero-Muse prior lifts real-window Muse 2 $k = 4$ $p_{\mathrm{bal}}$ 0.6989 → **0.8467** (AUC 0.9416, McNemar $p = 0.0063$); blind commit latch reaches **94.2% commits at 97.7% precision** (0%–3.2% white noise), **4/4 Holm-4** on 20 PhysioNet humans, **24/24** simulated locks in 9.25 ticks ($p_{\mathrm{Holm2}} = 0.0040$) | Offline Monte Carlo resampling of 46–60 Muse 2 windows + unseen fMRI targets (no live human loop yet); PhysioNet-only matches fused prior (0.8619 vs. 0.8620); adaptive centering beats fixed-threshold static control (rank AUC 0.9584, commits 26.5%) |
| **6. Exploratory Frozen-LLM Readout Swap** (`K10c`, $n = 24$) · *PRELIMINARY / HYBRID MC* | `results_pilot_k10c*` | Same 24 simulated trajectories via Wave 14A (**0.6504**, $p_{\mathrm{Holm3}} = 0.0060$), GPT-2 124M (0.6014), Qwen2.5-0.5B (0.6069 BOS / 0.5326 no-BOS); all hold `max_skeleton_kl` $\le 4.7 \times 10^{-16}$ | Exploratory ($n = 24$, 4 stories; frozen receipt predates 4 committed code fixes); frozen LLMs show null steering vs. severed ($p = 0.48$–$0.65$) and code boilerplate even with BOS; cross-tokenizer self-PPLs not comparable |

---

## Fast Self-Contained Verification (`< 2 s` CPU)

```bash
cd platonic-manifolds
python3 papers/09_zero_nn_closed_loop_eeg_language_diffusion/reproduce.py
python3 papers/09_zero_nn_closed_loop_eeg_language_diffusion/generate_figures.py
```

## Contents
- [`MANUSCRIPT.md`](MANUSCRIPT.md) — Complete self-contained preprint draft (`v0.4.0`), organized along the neural signal-quality ladder with Introduction, Results, Discussion, consolidated Provenance/Methods/Lean Appendix A, 5 embedded publication figures, and 22 cited References.
- [`figures/`](figures/) — 5 high-resolution (300 DPI) receipt-driven publication figures (`fig1` conceptual schematic + `fig2`–`fig5` single-metric uncertainty panels), deterministically regenerated by [`generate_figures.py`](generate_figures.py).
- [`generate_figures.py`](generate_figures.py) — Deterministic pure-Matplotlib figure generator loading every plotted datum directly from the pinned JSON receipts.
- [`references.bib`](references.bib) — Verified BibTeX bibliography (all 22 entries cited in `MANUSCRIPT.md`).
- [`reproduce.py`](reproduce.py) — Fast (`< 0.1 s`) pure-NumPy verifier auditing live algebraic identities (`Edges 22–27`), exact byte size + 64-char SHA-256 of the 102.8 KB prior, exact 64-char SHA-256 + headline assertions across all 15 pinned JSON receipts, and presence of all 5 figures.
- [`paper.json`](paper.json) — Machine-readable `schema_version: 1` portal manifest validated against `site/scripts/paper_manifest.mjs`.
- [`audits/`](audits/) — Archived verbatim independent R1 and R2 Cold Adversarial Audit reports (`Claude Opus 5.5` R1 + R2 and `Codex GPT-6.3 Astra` R1 + R2).
