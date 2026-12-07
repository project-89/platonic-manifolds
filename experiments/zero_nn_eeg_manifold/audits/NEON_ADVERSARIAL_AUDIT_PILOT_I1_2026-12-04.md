# Cold Adversarial Referee Audit — Pilot I1 (Commercial Zero-ML EEG Headphone Form Factors)
Date: 2026-12-04
Auditor: Fresh Cold Adversarial Referee (`8178a395-0993-4057-b93e-26cfb3d891eb`)
Files Audited:
- `run_pilot_i1_headphone_montage_physics.py`
- `results_pilot_i1_headphone_montage_physics.json`

## Verdict: **PASS WITH MINOR CAVEATS (`0` P0s)**

All JSON numbers reproduced to `0.0000`; `0` spatial CAR leakage (bit-for-bit `0.000e+00` perturbation check); `0` NN/ML imports; `0` local path leaks.

### Verified Significance Across `N = 20` Unseen Humans (Band5 `mean_within_subject_auc` vs `0.50`)
- **`muse_4ch_fpz_ref`:** Left/Right `0.5508` (`p = 0.056`, n.s.); Fists/Feet `0.5451` (`p = 0.102`, n.s.).
- **`earcup_only_headphones_12ch`:** Left/Right `0.6182` (`19/20`, `p = 6.37e-6`); Fists/Feet `0.6178` (`16/20`, `p = 1.63e-3`).
- **`earcup_plus_arch_headphones_16ch`:** Left/Right `0.6762` (`17/20`, `p = 6.03e-6`); Fists/Feet `0.7096` (**`20/20`**, `p = 1.24e-6`).
- **Symmetric `17ch` (`earcup_12 + arch_5`) ablation:** Left/Right `0.6672` (`p = 8.57e-6`), Fists/Feet **`0.7270`** (`p = 1.69e-7`, `98.6%` of `64ch`'s `0.7373`).
- **Paired test `16ch` vs `64ch` (`N = 20`):** Left/Right `+0.0275, p = 0.281` (statistical tie); Fists/Feet `-0.0277, p = 0.319` (statistical tie).

### P1 Caveats (Non-Blocking)
- **P1-1:** `cup_plus_arch_16` included `P7..` without `P8..`; symmetric `17ch` (`0.667` LR / `0.727` FF) confirms findings cleanly. Note `C5/C6` sit on the upper supra-auricular rim (~3–4 cm above earcup).
- **P1-2:** 239/240 CV folds clean (`alpha >= 21.54`); 1/240 (`lab_cap_64ch` EO/EC Band5 Fold 1) hit unclamped ridgeless limit `alpha = 0.1` (`fold1 wAUC = 0.9778` vs `0.9792` at `100.0`).
- **P1-3:** Frame `16ch` vs `64ch` on motor imagery as **statistical parity**, not superiority, and report `online_single_window_acc` (`0.588` LR / `0.577` FF) alongside threshold-free `wAUC`.
