# Cold Neon Xhigh Post-Run Adversarial Scientific Audit — `EXP-NEXT-16` (`CONV-022`)

- **Date:** `2026-12-01`
- **Target Artifacts:** `results/FINDINGS_EXP_NEXT_16_STAGE_S3_LIVING_MIND_2026-12-01.md` (`v1.1.0`), `results/exp_next_16_stage_s3_living_mind_results.json`, `experiments/exp_next_16_stage_s3_living_mind_confirmatory/`, `zero_nn/living_mind_organ_transplant.py` (`zero_nn v0.11.0`)
- **Locked Commit:** `2eb1ee929c336c71ac6866d9e9bfd290ff956e86` (`git_dirty_platonic_manifolds == False` in both Process 1 and Process 2)
- **R1 Verdict:** `REMEDIATE (0 P0 / 0 P1 / 3 P2)` *(all 3 `P2` items confined to Findings prose/candor; `0` numeric or code findings)*
- **R2 Final Verdict:** **`PASS (0 P0 / 0 P1 / 0 P2)`**

---

## R2 Final Verification Matrix (`PASS — 0 P0 / 0 P1 / 0 P2`)

Strictly read-only R1 and R2 audits completed (`0` writes on disk). All `12/12` confirmatory hypotheses, `20/20` mandatory non-statistical audits, `10/10` cross-process SHA-256 locks, real MLX trace integrity (`1,800` records across 4 offline models), `zero_writes_to_foundation`, and `77/77` unit tests passed with `0 P0 / 0 P1`. All 3 R1 `P2` prose/candor findings in `FINDINGS v1.1.0` are cleanly closed:

| R1 ID | Severity | Status | Verified R2 Evidence (`FINDINGS v1.1.0`) |
|---|---|---|---|
| **`P2-1`** | P2 | **CLOSED** | `FINDINGS:131` accurately reports `cos = 1.000000` recall fidelity across `180/180` test problems (`min = 0.9999999999999998`, `max = 1.0000000000000004`), `176/180` (`97.78%`) exact WTA-to-`argmax` agreement, and the exact `4/180` tight near-tie flips (`top-2` margin `0.0039–0.0260`; `pid 160313` wrong → correct, `pid 160323` wrong → wrong, `pids 160391, 160445` correct → wrong; net `+1/60` on `D1`, `-2/60` on `D3`, `-1/180 = -0.56 pp`). |
| **`P2-2`** | P2 | **CLOSED** | `FINDINGS:45` cleanly updated to `### All IUT Subtest Breakdowns (Computed from Unrounded JSON Values; No Double-Rounding)`. |
| **`P2-3`** | P2 | **CLOSED** | `FINDINGS:19` cleanly adds inline `(descriptive)` qualifiers to `Sharp Fused p=4 (69.44%, descriptive)` and `Raw Equal Pool 4-Model (62.22%, descriptive)`. |

---

## Independent Verification Record (All 5 Pillars Verified)

### 1. 100% Numeric & Statistical Transcription Audit (Programmatic)
- **Zero transcription or double-rounding errors (`0` mismatches)** across all tables, prose `pp` differences, `4dp` 95% bootstrap CIs, `W/L/T` counts, `p_raw`, `p_holm`, wall times (`3769.49 s` P1 / `119.06 s` P2), oscillator race counts, step totals (`302,859 + 4,341 = 307,200`), global invariants, and all `20+1` audit gates.
- **From-Scratch Exact $2^{20}$ Directional Paired Wilcoxon & Holm-3 Recomputation (`< 1e-15` match across all `12/12` hypotheses):**
  - Borderline **`H1c` (`soft_gated_4model` vs. `winner_mosaic_4model`)** verified via both exact sign-flip DP and independent brute-force $2^{13} = 8,192$ enumeration: `9` wins / `4` losses / `7` ties (`m = 13` nonzero folds), `W+ = 76.0`, `E[W+] = 45.5`, exact two-sided tail = **`272 / 8192 = 0.033203125`** (`p_raw = p_holm = 3.3203e-02 < 0.05`, strictly more conservative than unrounded-float `scipy.stats.wilcoxon(method="exact") = 0.026611`).
  - **Family 2 (`8/8` subtests):** Reconstructed teacher `mc6_fold_accs` directly from raw `.jsonl` trace files (`H2a`) and verified `H2b`/`H2c` exact `< 1e-15`.
  - **Family 3 & `R3`:** Bit-exact live in-memory replay of `run_family3_deep_stacked_multitasking_and_r3` confirmed every mean, `min_pop_cos = 0.9999999999999998`, `oscillator_audit` (`1,560` ODE races, `480` recalls, `120` WTA), `R3` (`20/20`, `596.3 KB`, `0.0` state & post-pop readout diff), and `H3a..H3c`.
  - **Family 4:** Spot-verified Fold 0 live (`all_filler_fp = 0`, `S3 F1 = 1.0000`, `D4 F1 = 1.0000`) and verified exact `2 / 2^20 = 1.907349e-06` (`p_holm = 5.722046e-06`).

### 2. 10-File Live SHA-256 Lock Chain & Clean Git State
- **10/10 exact 64-hex match** across **Live Disk == P1 Manifest == P2 Results JSON == `FINDINGS v1.1.0`**:
  - `preregistration_md`: `5bd5bfca304c384a7817f0d9775325e986aaec232e89c182d2dcd75ef74bc950`
  - `collector_py`: `a98586b4aa828db2180dd3eb607193be5d7046314ef448e05900aea157d5eec6`
  - `bench_py`: `c5522e5a502614e05cb3f14437e1607a240145d6642666cb2e3e36555865e3e9`
  - `living_mind_organ_transplant_py`: `3e9e51c30c1211a360b67cf80077e43360a9e0aca0f9fa1de3fe57bf3d2931eb`
  - `d433_body_py`: `56193cd21d89214af81d1bfad57c3db5f1790c216520487d23932f2803c231da`
  - `problems_json`: `f88ecec016c5fa8d1b790eb342e7aaadad1a7ddc1226f87844a145a913fbb810`
  - `trace_qwen3_4b`: `8d0cae11f747d064cbb6dfaaf5f7303aa758e7e26846a34b15f73f0da7dc61ea`
  - `trace_phi4_mini`: `e3be568bf292c6fd411118b3f70dc4f6544873a086bb74097d841ce57709d0d8`
  - `trace_gemma3_4b`: `47468985f0507dd0207bb251f1f15e69811fda8732f2ad444e7321d14b9e0111`
  - `trace_qwen3_06b`: `84762d0e2c2e049089edea4e3380b6cd9422a1e678f0eacc459a8ab2b63f274c`
- **Git & Foundation Integrity:** `git_dirty_platonic_manifolds == False` in BOTH Process 1 and Process 2 at `HEAD == 2eb1ee929c336c71ac6866d9e9bfd290ff956e86`; `0` diff on all tracked locked files; `zero_writes_to_foundation == True`.

### 3. Real MLX Trace Integrity, Zero-`argmax`, Invariants & Regression Hygiene
- **`1,800` genuine single-draw MLX traces** (`450` × 4 offline snapshots), `0/1,800` cross-process parser mismatches, `0` sequence overlap (`train vs test`, `test vs EXP-NEXT-15`, `train vs EXP-NEXT-15`).
- **`zero_ml_imports == True`**, **`zero_argmax_in_wta_ast == True`**, **all 4 global invariants `< 1e-13`** (`orth = 1.0231e-14`, `det = 1.1324e-14`, `noether = 1.7764e-15`, `abelian_comm = 5.6891e-15`).
- **`pytest -q`:** **`77 passed`** (`77/77` PASS), `0` diff across all 15 earlier functional `zero_nn` modules vs. `a402122`, `0` local machine-path or PII leaks.
