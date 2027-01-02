# Cold-Start Post-Run Independent Audit Record — Experiment NA-3

- **Audit Disposition:** `AUDIT PASSED WITH GUARDRAILS` (`0 P0 / 0 P1 / 1 P2`)
- **Scientific Verdict:** `PROVEN (Lean 4)` (`6/6` theorems, `0 sorry`, standard axioms only) + `MEASURED (Audited)` — **HONEST MIXED OUTCOME** (`overall_pass = False`, `1/5` composite gates, `19/25` checks, `15/16` pre-registered within-family Holm–Bonferroni tests)
- **Independent Cold-Start Auditor:** `codex / gpt-6.3-astra` (`reasoningEffort: xhigh`, read-only)
- **Audit Thread:** [NA-3 Cold-Start Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A66a794a2-ef05-4911-8ba2-4bc2ee963cc2%3Adelegate-task%3Ana3-postrun-audit-astra)

## 1. Custody, Formal Proofs, & Deterministic Replay Receipts

| Verification Item | Independently Verified Receipt |
|---|---|
| Branch | `research/na3-compactification-and-partial-shifts` |
| `PIN` commit | `595befab382ba9419c790202fc81e829475c2b8a` |
| `ARCHIVE` commit (`ARCHIVE^ == PIN`) | `553a1814279d0389f8102ce2b695c4753ee0a64d` |
| `PIN -> ARCHIVE` delta | Strictly 6 archive additions (`0` code/Lean/protocol edits) |
| Locked 12-file `source_bundle_sha256` | `0ad4ce7d3421d0e219a8dc0d523af9423fac7721c55cc777c5724200580147ad` |
| Lean 4 proof (`NonAbelianCompactificationAndCrossGroup.lean`) | `c9b0e562e3a040aa36cdb8845fb1a647d74be38c0d002b2138c6a10c3eb65a8d` (`6/6` theorems, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`, dual-mode verified) |
| Lean 4 receipt (`receipt.json`) | `928899929869fa8b3857b1240c9e41ae95fa9d12462391264e59f7bfa07263be` |
| Dual-mode unit tests (`-B -O` & `-B`) | `10/10 PASS` / `10/10 PASS` |
| Archived `per_world.jsonl` SHA-256 | `98b271f82ab5f26cf068c254aff6ff397b0844d1eb67e3f761ce004b23e09201` (byte-identical in `-B -O` & `-B` replays) |
| Archived `raw_arrays.npz` SHA-256 | `9e9526d71b7012ba3caa726615d4f13c2afa4b4083507350fe5dc9b240752624` (`108` arrays / `8,810` values finite & consistent; byte-identical in both replays) |
| Archived `summary.json` SHA-256 | `fc17ba6591f64111e4321485479089fac1547ed382aa989d2804ad2813bd8647` (identical modulo `git_head` to both replays `9ee09597...`) |
| Archived `run_metrics.json` SHA-256 | `a315122cbacf7403888fc4f13a4f7d1613f0675c1e1432f4a0bbef3aeda85865` (`744.269s`, `232.22 MiB` peak RSS, `8` workers) |
| Fresh in-memory world replays | `G3_S_3xS_3_1`, `G4_D_4xD_4_7`, `G5_S_4_to_A_4xZ_2_0` bit-for-bit identical |
| Workstation absolute-path leaks | `0` (including decompressed NPZ contents) |
| Non-blocking `P2` note | Pre-run `REVIEW.md` (locked in `PIN`) contains private T3 thread URIs; portable tables & digests are recorded here and in `README.md` without modifying `PIN`. |

## 2. Independent Recomputation Summary (`SEALED`, `[9,200,000, 9,300,000)`)

- **All `97/97` metrics, `25/25` check outcomes (`19` PASS, `6` FAIL), `5/5` composite gate verdicts (`1` PASS, `4` FAIL), and `16/16` Holm–Bonferroni tests (`15` PASS at `8W/0L/0T, p_holm = 0.015625`, `1` FAIL `F4_2` at `6W/2L/0T, p_holm = 0.14453125`) matched independently.**

| Gate | Checks | Holm | Composite Verdict | Key Measured `SEALED` Outcome |
|---|---:|---:|---|---|
| Gate 1 (`gate1_formal_and_dim_sweep`) | `4/5` | — | **FAIL** | `6/6` witnesses, `0` gauge err, `Stay` drops `0.9925 -> 0.4350` (`min drop 0.39`), `KK` mean gap `+0.2975` (`0.7325` vs `0.4350`), missed `> 0.10` on `G1_S_3xD_4_2` (`+0.05`). |
| Gate 2 (`gate2_expansion_isolator`) | `4/5` | `4/4` | **FAIL** | `KK = 99.6%/98.9%` (`39/192` perfect = `2.79x O`, `3.25x SO`), `Stay = 100%/100%` (`44/192` = `3.14x O`, `3.67x SO`, `8/8` vs SO), `F1_1..F1_4` all `8W/0L/0T`; missed `KK >= 7/8` wins vs `SO(r)` (`6/8`). |
| Gate 3 (`gate3_compactification_isolator`) | `3/5` | `4/4` | **FAIL** | `KK = 85.4%` atomic / `72.8%` 4-hop (`median Kr = 4.28x`) vs `Stay = 47.3%/29.4%` (`+43.4 pp`), `Frozen = 42.4%`, `Abelian = 26.8%` (`F2_1..F2_4` all `8W/0L/0T`); missed `>= 0.90` means & `min Kr = 2.4885 < 2.50`; `Native = 83.8%` (`-11.0 pp` compactification tax). |
| Gate 4 (`gate4_partial_factor_quarantine`) | `5/5` | `4/4` | **PASS** | `A = 100%`, `B1 = 86.9% F1` (`min Kr = 3.47x`, `mean Kr = 14.72x`) vs `Frozen = 36.8%`, `End-of-A Matched-K = 50.6%`, `Abelian = 40.5%` (`F3_1..F3_4` all `8W/0L/0T`), `B2 = 93.3% F1 / 88.4% F2_new`, `F_obs(B2) > F_obs(B1)` on `8/8`, `0.0%` cumulative lookup. |
| Gate 5 (`gate5_crossgroup_streaming`) | `3/5` | `3/4` | **FAIL** | `A = 98.3%`, `B = 95.1%` vs `45.6% Frozen` (`8W/0L/0T`), thermostat `0.0016 -> 0.300 -> 0.00004` (`8/8`), `C1` capital `8W/0L/0T`, `C1` melting `min 1.76x / mean 4.68x / melt 61.8%`, `C2 = 89.4%` vs `42.3% Abelian` (`8W/0L/0T`); missed `C1 >= 0.75` (`69.1%`), `C2 >= 0.90` (`89.4%`), and `F4_2` (`6W/2L`, `p = 0.1445`; both losses on `S_4 -> A_4 x Z_2`). |

## 3. Mandatory Scientific Guardrails (Verbatim from Cold-Start Audit)

1. **Overall verdict.** NA-3 is a MEASURED (Audited) honest mixed outcome. `overall_pass=False`, 1/5 composite gates, 19/25 checks and 15/16 preregistered within-family Holm–Bonferroni tests passed. Gate 4 alone passed its complete conjunction. All six failed checks and the unsuccessful statistical comparison remain part of the result.

2. **Formal scope.** The six PROVEN (Lean 4) theorems certify exact analytical statements under their stated premises. Finite-step convergence, floating-point implementation fidelity, empirical accuracy, selective retention and successful cross-group reorganization remain empirical questions. The formal results do not confer an empirical gate pass.

3. **Dimensional sweep.** Gate 1 failed. Moderate expansion produced mean four-hop accuracy 0.99750 for KK and 0.99250 for Stay. At half-N expansion, KK recovered 0.73250 against Stay at 0.43500, with mean improvement 0.29750. Seed 9200102 improved by only 0.05, missing the required strict improvement above 0.10. Native-r averaged 0.88250, leaving a 0.15000 absolute over-expansion cost after compactification.

4. **Expansion and orientation.** Gate 2 failed despite 39/192 perfect KK replicas and 44/192 perfect Stay replicas against 14/192 native O(r) and 12/192 native SO(r). KK won replica-mean cross accuracy against native SO(r) on only 6/8 worlds, below the required 7/8. Stay won 8/8. The significant Family 1 native comparisons use O(r). The stronger orientation-matched KK criterion remains unmet.

5. **Compactification and native-r.** Gate 3 failed. Under nominal 18% non-duplicate replacement corruption, KK achieved 0.85417 atomic and 0.72750 four-hop accuracy against Stay at 0.47309 and 0.29375. Both KK means missed 0.90. Native-r achieved 0.88281 and 0.83750, exceeding KK by 0.11000 in mean four-hop accuracy and winning that endpoint on 6/8 worlds. Compactification substantially mitigated excessive expansion while leaving a measurable cost relative to native-r.

6. **Coupling and spectral limits.** Gate 3's minimum clean-to-corrupt coupling ratio was 2.4884922901944115 on seed 9200301, below the locked 2.50 threshold. The KK median of 4.28274 exceeded Stay's 2.27949. The mean discarded spectral energy fraction was 0.58504. Theorem 2 requires a clean-subspace lower bound and sufficiently low tail energy for Rayleigh separation, with vanishing cross-covariance additionally required for exact eigenvector localization. Its premises were not established for the corrupted production worlds. Recovery combines dimensional reduction and subsequent living dynamics.

7. **Partial-factor preservation.** Gate 4 passed all five checks. B1 mean Factor-1 preservation was 0.86935, with every actual-corruption coupling ratio above 2.0 and a minimum of 3.47361. The two D_4 × D_4 worlds retained only 0.40000 and 0.73810. B2 achieved mean Factor-1 preservation 0.93331 and new Factor-2 accuracy 0.88363. These are aggregate successes with material individual failures.

8. **Realized poisoning and matched controls.** Gate 4 targeted half the generator channels. Actual incorrect targets averaged 34.10% of all B1 observations and 59.55% of Factor-2 observations across worlds. The pooled counts were 498/1,411 and 498/810 respectively. B1 and B2 matched observation-key multiplicities and recurring Phase-A triples. The uniform frozen control forked the identical living Phase-A state and used the living B1 mean coupling for both branches. Only B1 has a branch-specific oracle mean match.

9. **Cold living control.** Gate 4 cold_living exceeded living_thermo on B1 mean Factor-1 preservation, 0.91607 versus 0.86935. Its B2 preservation and new-factor means were 0.88084 and 0.85862. Gate 5 cold_living achieved 0.91750 on B, 0.61125 on C1 and 0.82875 on C2. These descriptive controls leave the necessity and general superiority of autonomous heating unresolved.

10. **Cross-group accuracy.** Gate 5 failed. Living A and B achieved 0.98250 and 0.95125. C1 achieved 0.69125 against the required 0.75, and C2 achieved 0.89375 against the required 0.90. The C1 living-versus-frozen comparison recorded 6W/2L/0T, raw and Holm-adjusted p = 0.14453125. Both losses occurred on S_4 → A_4 × Z_2, with 0.68 versus 0.83 and 0.41 versus 0.45. Frozen C2 averaged 0.93125, exceeding living C2. General cross-group adaptation superiority remains unconfirmed.

11. **Thermostat and capital.** Gate 5 showed stronger autonomous activation on C1 than B in 8/8 worlds, mean C1 terminal temperature 0.00004205, minimum new-to-old coupling ratio 1.75806, mean ratio 4.68166 and mean old-edge melt fraction 0.61765. Coherent C1 exceeded matched incoherent capital on 8/8 worlds. Fresh incoherent corruption averaged 71.32% after preserving inherited triples. These results support an internal dynamical response and coherent-capital advantage. They do not establish reliable behavioral reorganization or a monotonic intelligence law.

12. **Lookup and statistical scope.** Gate 5's 0/800 coverage refers to complete cumulative exact-triple four-hop paths. The 800 sampled queries comprise 764 distinct within-world query instances, and 8/168 individually held new-law atomic triples had appeared in earlier observations. The paired experimental unit is the world. Gate 5 covers six ordered non-isomorphic transitions with two additional replicates. The 15 successful tests each produced 8W/0L/0T and within-family Holm p = 0.015625. These findings establish the registered comparisons on the tested worlds and leave broader generalization open.

13. **Immutable negative custody.** Preserve the PIN, ARCHIVE, raw measurements, failed thresholds, unsuccessful comparisons and all controls permanently. Any revised expansion schedule, new cooling mechanism, threshold change or confirmatory interpretation requires a separately preregistered experiment with fresh sealed seeds.
