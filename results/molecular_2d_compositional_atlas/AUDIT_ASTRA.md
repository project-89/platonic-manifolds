# Independent Post-Run Audit — M2D-L20 (7B Pair + Lean 4)

- **Auditor:** Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`)
- **Locked Commit Audited:** `329e1c7e4f3a38c86b2eb22e22da94f83ee6f92e`
- **Confirmatory Summary SHA-256 (byte-identical replay):** `a9c4d2037621e65d3a2e4eccb851f92e0eae1423237164ec3893af9482289848`
- **Evidence Tier:** `PRELIMINARY / EXPLORATORY` (with 6 `PROVEN (Lean 4)` declarations in `CompositionalAtlas.lean`)
- **R1 Disposition:** `FIX BEFORE COMMIT` (reporting & interpretation corrections; all numerical receipts and Lean proofs verified)

---

## Story & Verdict

The experiment asked whether separately calibrated molecular traits could be combined to steer unfamiliar descriptions. The forced-choice evidence holds up, and the adaptive system's reported failure is genuine.

The biggest problem appears in open-ended writing. The scoring system sometimes mistakes a comparison with another molecule for a statement about the molecule being described. That mistake accounts for an entire headline result in one model.

Preserve the original measurements and failed controls. Correct the interpretation before archiving, and treat open-ended chemical identification as unresolved until it receives a more discriminating evaluation.

## Technical Details & Findings

### P0 — Scientific Blockers

1. **Qwen open-generation chemistry is a parser artifact.** All 52 primary chemistry parses on `fg_comp_open` come exclusively from `"than typical benzene derivatives."` All 39 credited joint successes depend on that comparison. Excluding that phrase in an independent sensitivity check reduces `exact_2of3` from `16.25%` to `0%` and the chemistry swap effect from `+12.08 pp` to zero. The locked numerical verdict reproduces, but the claimed semantic reversal fails (`raw/free_gen.json`, `experiments/molecular_2d_compositional_atlas/analyze.py`).
2. **OLMo open-generation baseline is also parser-sensitive.** Its repeated unpatched answer describes affinity for polar water versus nonpolar oil. The parser rejects all 240 as conflicts. Interpreting that answer as water-preferring gives a diagnostic baseline of `25%`, exceeding the primary `22.08%`. Withdraw the claim of clean open-generation transfer in both families.

### P1 — Reporting Corrections Required

- **Template passes:** OLMo passes **2/4** (`comp_4` layout = `48.33% < 55%`). Qwen passes **1/4** (`comp_2` chemistry = `54.50% < 55%`). Overall Tier 1 and `14/15` vs `12/15` counts remain correct.
- **Surgical independence:** The `3 × 3` matrix establishes small **net marginal accuracy changes**. Individual predictions frequently change (e.g., Qwen's polarity swap changes `1,405/2,400` chemistry predictions despite a `-0.625 pp` net drop). Remove `"untouched"` and exact independence language.
- **Forced-choice interpretation:** Explicitly disclose baseline-subtracted (`prior_cal`) ranking. Uncorrected raw patched rankings yield Qwen `13.46%` and OLMo `29.04%`. The reported `29.67%` and `46.58%` correctly measure the locked intervention effect.
- **Open layout:** OLMo primary (`α = 0.50`) contains zero Ångström or degree mentions, and `235/240` outputs reach the token limit without EOS. The cited `1.39 Å` and `3.2 Å` examples occur in the stronger diagnostic arm (`α = 0.75`).
- **Block 0:** Five checks determine the verdict. Shadow performance is a sixth diagnostic, which fails on layout. Both switches beat the previous frozen state; distinguish that comparator from environment-specific static controls.
- **Norm matching:** Full-run maxima are `1.6272948e-7` (Qwen) and `1.1920898e-7` (OLMo). Both pass tolerance, but the stated `<= 1.18e-7` bound is false.
- **Statistical interpretation:** OLMo unified-minus-modular CI includes zero. Its oracle advantage is descriptive, with an independent paired interval of `-0.58` to `+2.04 pp`. Avoid demonstrated superiority language.
- **Hardware and parity:** The receipts establish L4 execution and five mismatching sequences. They do not establish the stated VRAM figure or attribute those mismatches to a particular near-tie.

### P2 — Verified Passing Checks

- **Provenance PASS:** All 6 SHA-256 receipts, sealed sources, external bundle, and larger-model payload match. Zero workstation-path leaks within scope.
- **Independent replay PASS:** All 31 molecular arrays regenerated identically. Historical exclusion sets reproduced with zero overlap. All 366 forced-choice and 244 free-generation CI triplets reproduced. All 8,736 transcripts matched decoded token IDs.
- **Block A PASS against recorded metadata:** Both angle means and all reported component angles and radii match (original hidden-state bases are not saved in the archive).
- **Block 0 FAIL confirmed:** Independent prediction solves and gradient checks agree. The live-versus-static negative is correctly retained.
- **Lean PASS:** All 6 theorems in `experiments/molecular_2d_compositional_atlas/lean/CompositionalAtlas.lean` compiled with warnings as errors, `0 sorry`, and only `[propext, Classical.choice, Quot.sound]`.

---

## Author Resolution (Applied)

All P0 and P1 findings above were applied to `RESULTS.md`, `README.md`, and flagship preprint `v0.6.0` (including withdrawing substantive open-ended transfer claims on `fg_comp_open` while preserving locked numeric receipts, reporting both `prior_cal` and `raw_lp` forced-choice rankings, reporting individual choice-flip rates and per-stratum shifts alongside pooled net-marginal drops, fixing template pass counts `2/4` and `1/4`, norm maxima `1.63e-7` / `1.19e-7`, Block 0 5-check + 6th shadow diagnostic framing, oracle descriptive parity, and hardware/parity wording). Locked archive receipts (`summary.json`, `raw/*`, `receipts.sha256`) were preserved unchanged.
