# Paper 11 — Past–Future Hankel Realization and a Living Pure-Physics External Hippocampus for Frozen Language Models

- **Author:** Michael Sharpe (`project-89`)
- **Date:** 2026-12-23 · **Version:** `1.0.0` · **License:** `CC-BY-4.0`
- **Epistemic Tiers:** `PROVEN (Lean 4)` · `ALGEBRAIC IDENTITY` · `PRELIMINARY / EXPLORATORY`
- **Files:**
  - [MANUSCRIPT.md](MANUSCRIPT.md) — Complete Markdown manuscript (plain-English executive summary + formal theory + all 3 empirical tracks + honest negatives)
  - [main.pdf](main.pdf) / [main.tex](main.tex) — Compiled typeset PDF and LaTeX source
  - [paper.json](paper.json) — Machine-readable v1 manifest with all 21 Lean 4 declarations and all 10 receipt SHA-256 hashes
  - [reproduce.py](reproduce.py) — Cryptographic receipt verification, statistical recomputation (including joint 12-test Holm), path-leak check, and dry-run replay
  - [generate_figures.py](generate_figures.py) — Deterministic regeneration of all 4 publication figures directly from committed JSON receipts
  - [audits/AUDIT_PAPER11_R1_ASTRA_2026-12-23.md](audits/AUDIT_PAPER11_R1_ASTRA_2026-12-23.md) — Verbatim Round 1 cold-start manuscript & numbers audit (Codex GPT-6.3 Astra High)
  - [audits/AUDIT_PAPER11_R2_ASTRA_2026-12-23.md](audits/AUDIT_PAPER11_R2_ASTRA_2026-12-23.md) — Verbatim Round 2 bounded verification audit (Codex GPT-6.3 Astra High; final P1-2 & P2 text fixes applied immediately after R2)
  - [audits/AUDIT_SUMMARY_ZNH1_ZNH2_ZNH3_ASTRA_2026-12.md](audits/AUDIT_SUMMARY_ZNH1_ZNH2_ZNH3_ASTRA_2026-12.md) — Author-compiled pre-lock code audit process log

## Quick Reproduction & Verification

```bash
# 1. Verify all 10 committed JSON receipt SHA-256 hashes & recompute all Holm p-values (< 2s)
python3 papers/11_past_future_hankel_living_hippocampus/reproduce.py

# 2. Full unit-test + pure-NumPy dry-run -IB == -IBO parity replay + regenerate figures
python3 papers/11_past_future_hankel_living_hippocampus/reproduce.py --replay-dryrun --figures
```
