# Flagship Preprint Audit — Astra (Experimental Rigor, Claims & Offline Reproducibility)

- **Auditor:** Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`)
- **Manuscript Audited:** *A Molecule Without Its Name* (`v0.6.0` R1 draft)
- **Evidence JSON SHA-256:** `8095ede3bce8d580a2f593ba65c1d477c59e71cbb56e80e99ae32d9ab8caa185`
- **Replay Verification:** Offline CPU replay PASS (`8/8` local raw `.npz` suites PASS, `31/31` receipt digests PASS, `16/16` fresh Lean 4 kernel checks PASS with zero unapproved axioms)
- **Disposition:** `FIX BEFORE COMMIT`

## Plain-English Verdict

The experiments show real steering and reproduce cleanly offline, including all 16 Lean 4 declarations and all archived receipts. However, the draft overstates three crucial points: the headline forced-choice metric measures baseline-subtracted score lift (`prior_cal`) rather than raw unadjusted model preference (`raw_lp`); aggregate `3 × 3` selectivity hides substantial individual trial flips that cancel out when averaged; and Qwen's open-ended (`fg_comp_open`) chemistry signal is a regex parser artifact matching `"than typical benzene derivatives"`.

## Key P0 Scientific Blockers

- **P0.1 — Qwen `fg_comp_open` chemistry parser artifact:** All `52/240` primary chemistry parses come from `"than typical benzene derivatives"`. Sensitivity exclusion drops Qwen `fg_comp_open` `≥ 2/3` from `16.25%` to `0%`, chemistry swap from `+12.08 pp` to `0`, and Tier 1 from `PASS` to `FAIL`. Preserve locked numeric receipts and withdraw substantive open-ended compositional transfer claims.
- **P0.2 — Baseline-subtracted (`prior_cal`) vs. raw patched preference (`raw_lp`) forced-choice ranking:**
  - `L19A Qwen`: `80.27%` (`prior_cal`) vs `50.00%` (`raw_lp`)
  - `L20 OLMo routed`: `46.58%` (`prior_cal`) vs `29.04%` (`raw_lp`)
  - `L20 OLMo raw add`: `58.25%` (`prior_cal`) vs `25.88%` (`raw_lp`)
  - `L20 Qwen routed`: `29.67%` (`prior_cal`) vs `13.46%` (`raw_lp`)
  Define `prior_cal` explicitly everywhere and report both rankings side-by-side.
- **P0.3 — Individual decision flips concealed by aggregate marginal accuracy:** Qwen `swap_P_only` flips `1,405/2,400` (`58.54%`) individual chemistry winners despite `-0.625 pp` net drop; OLMo `swap_C_only` flips `463/2,400` (`19.29%`) layout winners despite `+0.04 pp` net change. Report transition counts alongside aggregate effects and replace "untouched / zero cross-talk" language.

## Key P1 & P2 Corrections

- Restrict `"wordless"` strictly to molecular graph features (transport uses supervised ridge maps calibrated against textual class prototypes; novelty is unseen scaffolds, unseen exact molecules, and zero combined prose).
- Align Equations 1–6 precisely with code (fixed anchor couplings in Eq. 3; neighbor count, clipping, normalization in Eq. 4; unit-RMS clipped `[-1.5, 1.5]` binary coords in Eq. 5; normalization qualifiers in Eq. 6; query-edge-only plasticity).
- Scope Lean Theorems 2.2 (conditional exact optimality, not Float64 convergence; disclose `25/25` scaling fits missing tight tol) and 2.4 (idealized linear readout, not nonlinear decoded independence).
- Remove `"every baseline"` and `"ceiling"` (`OLMo unified_static = 47.50% > 46.58%`; `routed - oracle_12` CI `[-0.58, +2.04] pp`).
- Clarify `ex2` means **at least two** traits correct (`≥ 2/3`) in text and `make_figures.py`; explain half-credit for conflicts/third-class responses; note only option-naming OLMo `α=0.50` had `3/3` swap reversals (`α=0.75` diagnostic had no swap arms); note `234–235/240` OLMo open outputs lacked EOS within token budget.
- Distinguish git-tracked replay, local raw `.npz` replay, and archived-summary-only fields in `reproduce.py` / text / `README.md`.
- P2 fixes: `L18` swap `38.6%`, `L19B` OLMo swap `36.0%`, max norm mismatch `1.63e-7`, max off-diagonal `1.125 pp`, `L15` matched full `70.47%` vs tail `70.94%`, `L19A` `122` total scored conflicts and `0` both-correct FG1 pairs.
