# Paper 11 — Past–Future Hankel Realization and a Living Pure-Physics External Hippocampus for Frozen Language Models

- **Author:** Michael Sharpe (`project-89`)
- **Date:** 2026-12-23 · **Version:** `1.0.0` · **License:** `CC-BY-4.0`
- **Epistemic Tiers:** `PROVEN (Lean 4)` · `ALGEBRAIC IDENTITY` · `PRELIMINARY / EXPLORATORY`
- **Files:**
  - [MANUSCRIPT.md](MANUSCRIPT.md) — Complete Markdown manuscript (plain-English executive summary + formal theory + all 3 empirical tracks + honest negatives)
  - [main.pdf](main.pdf) / [main.tex](main.tex) — Compiled typeset PDF and LaTeX source
  - [paper.json](paper.json) — Machine-readable v1 manifest with all 21 Lean 4 declarations and all 10 receipt SHA-256 hashes
  - [reproduce.py](reproduce.py) — Receipt SHA-256 verification, path-leak scan, recomputation of selected summary metrics and recorded sign-flip/Holm p-values (including joint 12-test Holm), and optional dry-run replay/figure regeneration. **Scope caveat:** does not rerun live GPU inference or retain the validation corpus; raw H2/H3 rows are not retained, so it does not recompute every table cell, p-value, or figure claim.
  - [generate_figures.py](generate_figures.py) — Deterministic regeneration of all 4 publication figures directly from committed JSON receipts
  - [audits/AUDIT_PAPER11_R1_ASTRA_2026-12-23.md](audits/AUDIT_PAPER11_R1_ASTRA_2026-12-23.md) — Verbatim Round 1 cold-start manuscript & numbers audit (Codex GPT-6.3 Astra High)
  - [audits/AUDIT_PAPER11_R2_ASTRA_2026-12-23.md](audits/AUDIT_PAPER11_R2_ASTRA_2026-12-23.md) — Verbatim Round 2 bounded verification audit (Codex GPT-6.3 Astra High; final P1-2 & P2 text fixes applied immediately after R2)
  - [audits/AUDIT_SUMMARY_ZNH1_ZNH2_ZNH3_ASTRA_2026-12.md](audits/AUDIT_SUMMARY_ZNH1_ZNH2_ZNH3_ASTRA_2026-12.md) — Author-compiled pre-lock code audit process log
- **Review status:** Codex GPT-6.3 Astra R1/R2 are automated AI model audits, not human peer review. Both returned NO-GO pending corrections; the listed text corrections were applied, but no R3 closure audit exists, so the NO-GO verdicts remain open in the audit record. Empirical results remain `PRELIMINARY / EXPLORATORY`. **Reproducer scope:** `reproduce.py` verifies the 10 receipt SHA-256 hashes, checks for workstation path leaks, recomputes selected summary metrics and recorded exact sign-flip/Holm p-values from available receipt rows, and can optionally replay dry runs and regenerate figures; it does not rerun live GPU inference, does not retain the validation corpus, and cannot reconstruct raw H2/H3 rows (not retained), so complete raw-row recomputation of every table cell, p-value, and figure claim is not available.

## Quick Reproduction & Verification

```bash
# 1. Verify all 10 committed JSON receipt SHA-256 hashes, recompute selected summary metrics & recorded Holm p-values (< 2s); does not rerun live GPU inference or reconstruct raw H2/H3 rows
python3 papers/11_past_future_hankel_living_hippocampus/reproduce.py

# 2. Full unit-test + pure-NumPy dry-run -IB == -IBO parity replay + regenerate figures
python3 papers/11_past_future_hankel_living_hippocampus/reproduce.py --replay-dryrun --figures
```
