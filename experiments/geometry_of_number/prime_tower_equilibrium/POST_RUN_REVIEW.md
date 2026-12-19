# Experiment R-X13 Independent Cold Post-Run Audit

**Auditor:** Independent read-only cross-provider audit (`codex / gpt-6.3-astra`, `reasoningEffort: xhigh`).  
**Disposition:** **VERIFIED — READY TO PUBLISH** (approved for publication as an audited mixed result: `89/91` checks, `4/6` strict gates, `overall_pass = false`, zero blocking scientific, statistical, provenance, or reproducibility defects).

## Audited Summary

- **Git Custody — PASS:** Clean worktrees, branch `research/faithful-gauge-coherence-capital`, `HEAD == ARCHIVE` (`a74c257291993997a3b2bbd7a2907d6843fe9559`), `ARCHIVE^ == PIN` (`6a92c9f730d786dbf13dc8ac6c188c3c0612ddb2`), zero diff on all 10 `BUNDLE_FILES`, zero absolute workstation path leaks across 21 audited files, zero blobs `> 10 MiB` (largest audited file `242,344` bytes).
- **Cryptographic Integrity — PASS:** All 10 bundle file digests (`pre_run_bundle_sha256 = 4f704f12c13befe2d6543c406b6dc7ac52c600f1d826774381a29f3fcdcdbe41`), 4 deterministic artifact digests, 5 `receipts.sha256` entries, and 10 upstream Foundation digests independently matched.
- **Lean 4 Kernel Re-Verification (`-B -O`) — PASS:** `15/15` declarations verified with `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, Foundation `HEAD = 18f6765b378fb3f6eda61cf53f9e10a4984bac7b`, exact `receipt.json` match; `9/9` pytest tests passed.
- **Seed Disjointness & Data Integrity — PASS:** Exact `137` unique production seeds (`600001..600137`), strictly disjoint from `DEV` and all `237` prior R-X11/R-X12 seeds; all `223` derived SHA-256 solver streams unique; all `5,651` JSON scalars and `5,663` elements across `90` NPZ arrays finite.
- **Full Raw-to-Verdict Statistical Recomputation — PASS:** Independently reconstructed all `91` decisions, `30` confirmatory exact sign tests, Holm corrections, `10,000`-draw bootstrap intervals, and `103` summary values byte-for-byte.
- **Independent `-B -O` Spot-Check Replay — PASS:** Independently re-executed `14` production worlds (`600001, 600004, 600007, 600010, 600026, 600055, 600056, 600062, 600072, 600078, 600098, 600118, 600128, 600129`) across all 6 gates under `python3 -B -O`; all `15` JSON rows and all `14` corresponding NPZ arrays matched byte-for-byte (complementing the full 137-world `-B -O` replay `PASS` in `772.0s`). Independent finite-difference check of shared-bond dissipation agreed to `3.29e-11`; production Gate 5 replay confirmed bit-exact zero bond change in both frozen fork controls (`100.0%` preserved vs `8.53%` scrambled) and genuine evolution in `live_fork` (`95.29%`).

## Publication Guardrails Incorporated

1. **Exact status of the two missed checks:** Gate 3 (`z30_vs_fixed_gd05`: `100.0%` vs `90.5%`, `2/0/14`, `+9.5 pp`, CI `[0, 24.25] pp`, `p_sign = 0.25`) missed the mean-gain floor (`>= 15 pp`), positive CI, and `p_holm < 0.01`; Gate 6 (`fin_vs_rx12_anneal`: `98.0%` vs `80.5%`, `6/1/13`, `+17.5 pp`, CI `[4.75, 32.0] pp`, `p_sign = p_holm = 0.0625`) missed only the `< 0.05` sign-test cutoff (companion `p_wilcoxon = 0.015625` does not replace the pre-registered sign test).
2. **Terminology & hypothesis boundary:** `42 = 2 × 3 × 7` is accurately described as a composite modulus introducing the new prime factor `7`; `alpha_eq = 0.25` remains empirical relative to the independently recomputed worst-case conditional sufficient bound `0.40703308`; cross-place Gate 6 rescue (`96.47%` vs `84.12%` decoupled, `10/0/10`, `p = 9.77e-4`) is reported as directional (`98.0%` vs `98.5%` on finite place); and universal closure remains unestablished under strict all-gate rules.
