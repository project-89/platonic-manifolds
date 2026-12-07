# Cold Adversarial Referee Audit — Pilot I2 (Kunz T12 Pure-Physics 2-State Articulatory Manifold v2)
Date: 2026-12-04
Auditor: Fresh Cold Adversarial Referee (`e37f089b-7b59-4fc1-a862-030674881962`)
Files Audited:
- `run_pilot_i2_kunz_articulatory_manifold_v2.py`
- `results_pilot_i2_kunz_articulatory_manifold_v2.json`
- `cache/kunz2025/oof_kunz_t12_pilot_i2_v2.json`

## Verdict: **PASS WITH MINOR CAVEATS (`0` P0s)**

Every headline metric in `PRIMARY_i2_causal_online_val_locked` reproduced bit-for-bit; verified prefix-invariance and causal impulse tests (`max_abs_diff = 0.0` before perturbed trial); verified `0` banned NN/ML imports (even transitively); verified `0` local-machine path leaks.

### Paired Significance vs. Audited `F3c` Primary (`n = 100` Held-Out Inner-Speech Sentences)
- **Corpus WER:** **`0.4889`** (`199/407`) vs `F3c 0.6290` (`−0.1400`, 20k bootstrap 95% CI `[−0.2020, −0.0812]`, `p < 1e-4`; per-trial Wilcoxon **`p = 3.34e-5`**). Beats RuxyTrace e2e 49M-BiGRU + Qwen2.5-7B decoded WER (`0.5037`) and approaches RuxyTrace full-lattice (`0.4816`) with zero neural networks.
- **Word F1:** **`0.6163`** vs `F3c 0.5532` (`+0.0630`, Wilcoxon **`p = 0.00306`**).
- **Exact Verbatim Match:** **`16/100`** vs `F3c 8/100` (`+8`, McNemar **`p = 0.0215`**); **`15/98`** strictly novel (`14` unique novel strings; McNemar **`p = 0.0391`**; **`9`** novel exact hits missed by both RuxyTrace e2e and full-lattice).
- **Within `<=1w`:** **`38/100`** vs `F3c 29/100` (McNemar `p = 0.0784` 2-sided; `43/100` on `nobag` secondary arm).
- **Zero-LLM `CC_dirJW_50K` QA4 / QA2:** **`52/100`** (`p = 6.58e-9` vs 25% chance; neutral derangement null `24.6%`) / **`72/100`** (`p = 6.29e-6` vs 50% chance). Paired McNemar vs `F3c` (`46/100`, `70/100`) is n.s. (`p = 0.286` / `0.815`).

### Non-Blocking P1 Caveats
- **P1-1:** Credit the leap strictly to 2-state articulatory sub-phoneme oscillators (`substate2_lda_only`) + kinematic velocity/acceleration bank + causal online mean drift (honestly note `CORAL+Procrustes`, `Ridge30`, and multi-rate warps were rejected on `n=40` val).
- **P1-2:** Causality is strictly trial-to-trial / utterance-level causal (exact same contract as `F3c` and RuxyTrace), not `<200 ms` frame-streaming causal.
- **P1-3:** `nodrift` secondary arm ablates phoneme-field drift while keeping causal bag drift; `fit_coral_word_bag_prior` uses diagonal modality z-scoring; `"i am not hungry"` appears twice in `ev_img` (`15/98` novel hits = `14` unique strings).
