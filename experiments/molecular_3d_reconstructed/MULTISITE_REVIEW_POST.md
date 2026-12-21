# M3D-24 (`multisite01`) — Independent Post-Run Audit (`MULTISITE_REVIEW_POST.md`)

- **Auditor:** Codex / `gpt-6.3-astra` (`reasoningEffort: xhigh`, strictly read-only)
- **Thread:** `[Astra Post-Run Independent Audit of M3D-24 (multisite01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A415de67f-2e3e-4ec8-9f60-90d6f3174914%3Adelegate-task%3Am3d24-astra-postrun-audit-001)`
- **Verdict:** **`PASS for result integrity`**, with mandatory oracle-screening disclosure erratum recorded verbatim below (original locked outputs preserved unmodified)
- **Evidence Ceiling:** `PRELIMINARY / EXPLORATORY`

## Verified Custody, Reproducibility & Numerical Certification

- Commit 2 HEAD verified clean (`c68218049c73431c5dbf3628f09b8d4f0d90167e`), Commit 1 ancestor verified (`9b340e6d6108fcc11a895698d4ee7df4a1248387`), `0` tracked modifications before/after audit.
- `15/15` Commit-1 inputs, `4/4` sealed dual-7B pins, `4/4` output receipts, `39/39` evaluation shards + `4/4` dev shards verified PASS; `0` workstation path leaks; `7/7` unit tests under `-B` and `-B -O`; `13/13` Lean 4 theorems (`0 sorry`, standard axioms only).
- Independent parallel replay + verification-only mode reproduced `summary.json` (`c6eacd5f604058beb328fa6d37fcdf19b004b82a7a9e89fb4b4b79462067fc4b`) and `comparison.html` (`fa59cc220e88596927783333838e502d313710dfea660e4fe29f721ff298cf3b`) **byte-for-byte**.
- **67/67** trajectories requiring or receiving refinement certification passed (`min_amp = 2.02214e-9 > 1e-10`, `max_budget_err = 4.44089e-15 <= 1e-11`, `max_cond = 7.65143e10 < 1e12`, `max_dx_inf = 1.64027e-5 <= 1e-4`, `max_dF = 1.76992e-8 <= 1e-7`, `max_dIntLoss = 3.83476e-6 <= 1e-5`); exact `t = 0` parity verified across all switching arms (`<= 1.11e-16` averaging roundoff).
- Cohort integrity independently re-verified across `739` NPZ members, `1,565` structural records, `2,106` molecular records (`max cross-split ECFP4 = 0.397849`, `max historical/spent-dev ECFP4 = 0.397959`, `0` violations, `0.0` stored mirror & `Blind_2D` residuals, `0.0` `AC` `Chiral_Ring`).

## Independent Post-Hoc Mechanistic Sensitivity Checks (Astra)

1. **`G1` `Blind_2D` co-adaptation check:** Removing `Blind_2D` (`20.21%` weight) at fixed remaining amplitudes raised calibration loss (`0.136094 -> 0.137911`) while improving held-out MSE (`0.119402 -> 0.117824`), confirming calibration-driven co-adaptation with the shape-blind 2D kernel.
2. **`G2` / `G6` retained `NB_Ring` check:** Removing the `14.9969%` `NB_Ring` weight retained inside `env_chiral` raised refitted ring MSE from `0.016607` to `~0.903373`, directly accounting for the strong `wrong_env_frozen` control (`r = 0.9999509` correlation with `cav_live` ring scores, matching signs on `252/252` molecules).
3. **`G5` near-zero diagnostic note (non-blocking):** One reflection-projected diagnostic pair sits near machine-precision zero where floating-point tie handling can differ; primary `G5` endpoints (`I = 217/238`, `P = 109/119`, `p_KL = 0.0037 / 0.0951`, `+18.49 / +18.91 pp` over pooled `Chiral_All`, `p = 0.0001`) are unaffected.

## Verbatim Mandatory Erratum & Caveats Carried Into Commit 3

> **Oracle-screening erratum.** The M3D-23 ring screening receipt recorded `selected.ring.complete=false`. The locked `rg1..rg8` suite uses `ring_v2_stem_2`, with 32 candidate variants screened per recipient. Among the eight selected variants, strict neutral-centered bilateral screening passed 3/8 Qwen and 7/8 OLMo-2 slots. All eight selected slots exhibited positive antisymmetric separation in both recipients. The inherited statement "20/24 variants; excluded from rg1..8" is incorrect. This correction changes no dose-response curve, endpoint, statistical test or verdict.

> **Evidence and transfer boundary.** All empirical findings remain PRELIMINARY / EXPLORATORY. G6 reuses M3D-23's sealed molecule-independent dual-7B curves without fresh GPU execution or prompt screening. The ring-specific prompts say "cycloalkane" while 85/126 held-out ring pairs contain a heterocyclic target ring. Live and wrong-environment dose scales use conditional leave-one-component-out readout RMS at fixed calibration-learned coupling states. The coupling dynamics are not reintegrated inside each fold.

> **Inference boundary.** Component sign-flip tests use 9,999 deterministic Monte Carlo draws with the plus-one correction. Finite-sample randomization validity requires joint sign symmetry of the threshold-shifted component contrasts. That assumption is stronger than a zero-mean null, particularly for shifted discrete endpoints. Bernoulli-KL values are conservative concentration bounds over independent bounded component means.

> **Mechanistic boundary.** Retained ring-channel composition offers a supported explanation for strong frozen-control performance. Ring-to-chiral adaptation improved several comparisons, while the required shadow comparison remained inconclusive. Cross-motif distractor rejection showed substantial individual-accuracy gains, with the paired accuracy bound preventing gate clearance. G3 and G4 remain unavailable under their original component floors.
