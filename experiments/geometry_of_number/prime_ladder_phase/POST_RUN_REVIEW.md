# Experiment R-X14 Independent Cold Post-Run Audit

**Auditor:** Independent read-only cross-provider audit (`codex / gpt-6.3-astra`, `reasoningEffort: xhigh`).  
**Disposition:** **`VERIFIED — READY TO PUBLISH`** (approved for publication with the mixed strict verdict preserved explicitly: `90/93` checks, `3/5` strict gates, `overall_pass = false`, zero blocking scientific, statistical, provenance, or reproducibility defects).

---

## Audited Summary

- **Git Custody — PASS:** Clean worktrees before and after audit, branch `research/faithful-gauge-coherence-capital`, `HEAD == ARCHIVE` (`02aaab967e7301b031a79292f665026c76f5e0a0`), exact parent `ARCHIVE^ == PIN` (`6e8b603c4daec691d019df6843f7fb59dae548af`), Foundation pinned at `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`, `12/12` `BUNDLE_FILES` unchanged between `PIN` and `ARCHIVE`, exactly `7` archived result files added, `20/20` tracked R-X14 files identical to `HEAD`, `0` workstation path leaks (including decompressed NPZ contents), large-blob guard `PASS`, and `6/6` regression tests `PASS`.
- **Cryptographic Integrity — PASS:** Live bundle hash, independently hashed `PIN` blobs, and archived `manifest.json` matched `pre_run_bundle_sha256 = b3a5957fd85b43f533861ecfcd14fbc78ba8489248b6753aff8214dc30731497` verbatim; `5/5` `receipts.sha256` sidecar checks passed; all `9` archived result and proof SHA-256 receipts independently verified.
- **Lean 4 Kernel Re-Verification (`-B` and `-B -O`) — PASS:** Both `python3 -B` and `python3 -B -O` executions of `experiments/geometry_of_number/prime_ladder_phase_proof/check.py` succeeded against Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`Lean v4.31.0-rc1`, Mathlib `d568c8c09630de097a046763c17b9ea99f95f950`): `21` declarations (`11` theorems + `10` lemmas), `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, exact `receipt.json` match. Independently recomputed `K*(5) = 1.4742699694568586`, maintenance offset `0.8325353744254747`, and all five conditional `c*(N)`, `β_min`, and limiting `α_crit` constants (`30, 42, 66, 70, 210`).
- **Seed Disjointness & Graph/Data Integrity — PASS:** Exact `193` unique production seeds (`700001..700193`), `587` total distinct seeds across prior runs + DEV + production; `193/193` regenerated production graphs confirmed disjoint observed/held source-operation pairs, intended corruption counts, and correct composition targets; `6,620/6,620` JSON scalars and `7,012/7,012` elements across `22/22` NPZ arrays finite.
- **Full Raw-to-Verdict Statistical Recomputation — PASS:** Both `evaluate_all_gates(raw)` and a clean-room independent re-implementation without importing the archived evaluator reproduced `verdict.json` and `summary.json` **byte for byte**: `93/93` literal checks, `29/29` confirmatory paired tests, `15/15` exploratory paired tests, `44/44` bootstrap CIs, and `163/163` summary fields. Independent integer-binomial tails agreed to `<= 1 ULP` with zero inferential discrepancy.
- **Independent `-B -O` Production Worker Replay — PASS:** Independently re-executed `10` complete production workers under `python3 -B -O` across all five gates and every NPZ-archived seed (`700001, 700010, 700058, 700074, 700090, 700106, 700109, 700110, 700135, 700146`), achieving **`0` max absolute difference** across all `286` serialized JSON fields and exact byte-for-byte reproduction of all `61,478` bytes (`22/22` arrays) of `raw_arrays.npz` (complementing the author's full `193`-world `-B -O` bit-exact replay `PASS` in `1513.9s`).

---

## Independent Diagnosis of the Three Missed Checks

1. **Gate 3 (`z70_comp_ge_0.90 = 0.828571` vs `>= 0.90`; `z70_held_cos_ge_0.96 = 0.948964` vs `>= 0.96`):** Independent replay of all five imperfect `Z_70` live trajectories (`700109, 700110, 700112, 700117, 700119`) reproduced archived live metrics bit-for-bit. Four worlds (`700109, 700110, 700117, 700119`, accounting for `169/192 = 88.0%` of composition errors and `95.2%` of the held-cosine deficit) achieved `70/70` on all three translations and order-3 `×11` while suffering selective CLR weakening of genuine order-12 `×3` bonds (`25–45/63` genuine `×3` bonds `< 0.1`; seed `700110` mean genuine `×3` bond fell `0.8000 → 0.5825 → 0.2635 → 0.1423`, median `0.00521`, masked in global `W_r = 0.00982` by strong surviving bonds on other operations). Seed `700112` exhibited a distinct `Z_2` parity-shift ambiguity (`23/23` composition errors offset by `+35 mod 70`, `max_cos = 0.8969`). Labeled **`PRELIMINARY / EXPLORATORY`** pending causal follow-up (`R-X15`).
2. **Gate 4 (`pool_a45_mcos_vs_a08`):** Beat mean margin (`0.128728 >= 0.06`) and bootstrap lower bound (`0.070739 > 0`), with `19W / 5L / 0T` (reversals at `700123, 700124, 700126, 700135, 700136`), yielding exact sign `p_sign = p_holm = 0.003305 >= 0.001` (`FAIL`; auxiliary Wilcoxon `p = 6.354e-5` does not substitute for the primary sign test).

---

## Publication Guardrails Incorporated

All nine independent referee guardrails are preserved verbatim in [`README.md`](README.md), [`docs/geometry_of_number/PRIME_MANIFOLD_ROADMAP.md`](../../../docs/geometry_of_number/PRIME_MANIFOLD_ROADMAP.md), and `CONVERGENCE_LEDGER.md`:

1. Prominent `overall_pass = false` (`90/93` checks, `3/5` strict gates; Gate 3 `27/29`, Gate 4 `14/15`).
2. Explicit distinction between separation and arithmetic recovery (`Z_70` selective `×3` pruning tagged `PRELIMINARY / EXPLORATORY`).
3. Finite empirical coverage (`0/184` collapses at `α = 0.25`, `max_cos <= 0.917157` does not prove zero population collapse risk).
4. Control scope (`γ_d = 0.50` fixed baseline vs `3.83–4.15` scaled values does not isolate degree scaling from magnitude alone).
5. Empirical transition region (no sharp critical point proven; exploratory `α = 0.45 vs 0.25` held difference `0.00 pp`).
6. Explicit Adelic exploratory tradeoffs (`Arch vs R-X12 = -2.57 pp`, `Fin vs Decoupled = -0.21 pp`, external Archimedean cooling work).
7. Exact Lean conditional boundary (squarefree direct-sum character family, constructive `d = ∑(p_j - 1)` upper bound, ideal-witness premises with `>= m` coincident sites per shadow site, no convergence or single-pair exclusion proof).
8. Conservative `Z_42` `α = 0.45` strict bound `0 < ε < 0.01729175`; both `0.25` and `0.45` below `Z_70` limiting `0.525074`.
9. Explicit exclusions regarding PNT, RH, nontrivial zeta zeros, and a global adelic product formula; Gap 4 (`R-G6`) strictly deferred.
