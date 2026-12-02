# Post-Run Adversarial Audit — `EXP-NEXT-18` (`CONV-024`, `v1.1.0`)

- **Experiment:** `EXP-NEXT-18` (`CONV-024`, `v1.1.0`) — Strictly Blind 20-Fold Confirmatory Execution (`confirmatory_20fold_v18`)
- **Frozen Receipt:** `results/exp_next_18_reflexive_c5_and_mouth_results.json` (`platonic-manifolds @ 33e0ef4`, `dirty_pre = False`, `dirty_post = False`, `zero_writes_to_foundation = True`)
- **Auditor:** Fresh Cold Read-Only Post-Run Adversarial Referee Subagent (independent of Pre-Run Auditor; strictly read-only)
- **Date:** `2026-12-02`

---

## Round 1 Post-Run Audit — Verdict: **`REVISE` (Findings Prose Only; Frozen JSON Receipt `CERTIFIED SOUND` — `0 P0`)**

- **Finding Counts:** **`0 P0` (Blocking) / `2 P1` (Major) / `2 P2` (Minor)**
- **Independent Verification Passed (`0 P0`):**
  - Clean pre/post git lock `33e0ef4d5c0bdc2cf050924a5312dcec695717a4` == `git rev-parse HEAD`; `9/9` SHA-256 locks match disk byte-for-byte; `zero_writes_to_foundation = True`; `0` diff on all `17` earlier `zero_nn` modules vs `c599424`; `0/6` ML imports; `0` PII/local-path leaks across all `393` files.
  - Independently recomputed all `9` Holm-3 IUT hypotheses and `37` subtests from raw 20-fold `fold_metrics` (`0` mismatches at `1e-14`), confirming **`8/9` Holm-3 PASS**, **`9/9` `favorable_direction = True`**, and **`H2a` honest FAIL** (`active44_gt_zero`, `+0.01477`, `10/0/10`, `p_raw = p_holm = 0.674223`).
  - Verified exact oscillator totals (`101,760/101,760` recalls + `28,314/28,314` cleanups = `130,074` live `LivingMindS2Body` calls, `100.00%` single-lit, `0` abstains), `21/21` ordered mandatory audits, `5/5` pre-flight rulers, and fold-level forensic replays of `H1a` Fold 7 and `H2c` Fold 8 (both real physical/statistical behaviors, zero bugs).

### Findings to Remediate in `FINDINGS_EXP_NEXT_18_REFLEXIVE_C5_AND_MOUTH_2026-12-02.md`
- **`P1-1`:** Exact `H2a`/`H2b` `R2_full` & `R2_base` decomposition: do not attribute all `-0.0870` of `Passive_Open_Loop`'s `H2a` dilution solely to `WORLD_32`; show exact `WORLD_32` (`-0.0373`, `+0.4286 -> +0.3913`) + `Passive_SELF_12` (`-0.0499`, `+0.3915 -> +0.3416`) = `-0.0870` alongside `R2_full = +0.4434` (`Reflexive`) vs `+0.3416` (`Passive`).
- **`P1-2`:** Format `C3a Rad` in Table 5.1 in scientific notation (`1.11e-05` .. `1.95e-07`) rather than `0.0000`, and accurately diagnose the `~1e-05 rad` magnitude in Section 6.3 via `1/sqrt(50,257)` ambient tangent-probe dilution (`223x` compression on pre-flight octant), small visited Fisher geodesic diameter (`c3a_diam = 0.1702 rad`, `c2_n_segments = 5.97`), and candidly note `Random_Haar = 1.70e-05 rad` (`diam = 0.2469 rad`).
- **`P2-1`:** Candidly disclose fold-level mechanics: `H1a` Fold 7 (`fold_idx=6`, `82.50%` vs `Sham 98.33%`) extreme-noise Voronoi false-lock at Ep 1 `t=18` (`54.9 deg` noise, also depressing Fold 7 `o256_na` `comp_exact` to `5.08%`); `H2c` median/IQR (`+0.01730`, `[+0.01313, +0.02188]`, `18/20` folds `z > +7.5`) + Fold 8 opposite-sign CV cancellation (`-0.0006` nats); `H2b` `10/20` individual `pass_a`; and `H1c` `n_live_comp_heldout in [30, 76]` (median `49.5`, `0` degenerate folds).
- **`P2-2`:** Polish Table 5.1 `C2 Pass` to 1 decimal place (`12.5%` for `before_empty`, not `12%`), clarify Table 4.1 `Sham` mean `z = +0.01` vs median `z = -0.68` (Fold 8 leverage), refine `H1c` wrong-token rate (`1.08` mean wrong tokens per non-exact utterance), and standardize all scientific notation to 2-digit exponents.

---

## Round 2 Post-Run Re-Audit — Verdict: **`PASS`**

- **Finding Counts:** **`0 P0` (Blocking) / `0 P1` (Major) / `0 P2` (Minor)**
- **Strict Read-Only Confirmation:** `0` files created, edited, or deleted in either repository; frozen receipt `results/exp_next_18_reflexive_c5_and_mouth_results.json` (`sha256[:16] = bac4fa98d8371bd3`) completely untouched; all `9/9` `sha256_locks` match disk byte-for-byte; `0` PII/local-path hits across findings and audit documents.
- **Closure Verification (`4 / 4` Closed):**
  - **`P1-1` (`CLOSED`):** Executive Summary #5, Table 4.1 (`R2_full` and `R2_base (a44 / cond)`), and Section 6.1 report exact `R2_full = +0.4434` (`Reflexive`) vs `+0.3416` (`Passive`) and exact `-0.0371` (`WORLD_32`, `-0.0373` on `Reflexive`) + `-0.0499` (`Passive_SELF_12`) = `-0.0870` dilution decomposition.
  - **`P1-2` (`CLOSED`):** Table 5.1 reports `C3a Rad (diam)` in scientific notation (`1.11e-05` to `1.95e-07` with exact `c3a_diam`) and `C2 Pass (segs)`; Section 6.3 accurately diagnoses `~1e-05` rad via `1/sqrt(50,257)` ambient probe dilution (`223x` pre-flight octant compression) and small visited Fisher geodesic diameter (`0.1702` rad vs `Random_Haar` `0.2469` rad / `1.70e-05` rad).
  - **`P2-1` (`CLOSED`):** Candid fold-level disclosures verified exact for `H1a` Fold 7 (`82.50%` vs `Sham 98.33%`, `54.9 deg` Voronoi false-lock also depressing Fold 7 `o256_na` `comp_exact` to `5.08%`), `H2c` median `+0.01730` / IQR `[+0.01313, +0.02188]` / `18/20` `z > +7.5` / Fold 8 `-0.0006` nats (`z = -0.28`), `H2b` `10/20` individual `pass_a` (`14/0/6 > 0`), and `H1c` `n_live_comp_heldout in [30, 76]` (median `49.5`, `0` degenerate folds).
  - **`P2-2` (`CLOSED`):** Table 5.1 `C2 Pass` formatted to 1 decimal place (`12.5%` for `before_empty`); Table 4.1 footnote explains `Sham` mean `z = +0.01` vs median `z = -0.68`; Section 6.4 refines `H1c` to `1.08` mean wrong tokens per non-exact utterance; `0` single-digit scientific exponents remaining; `14/14` tables and `8/8` Fold-0 quotes verified byte-exact.

**Final Post-Run Certification:** **`PASS` (`0 P0 / 0 P1 / 0 P2`)** — Cleared for archival commit of `EXP-NEXT-18` (`CONV-024`, `v1.1.0`) results and findings.
