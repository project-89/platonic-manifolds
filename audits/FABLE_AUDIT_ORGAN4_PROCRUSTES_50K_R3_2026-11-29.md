Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 3 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Round-3 Adversarial Audit: Organ 4 Procrustes Gauge Transport × 50K Coherence Capital Atlas (v2.1.0)

**Date:** 2026-11-29 · **Mode:** read-only. No repository file was created, edited or deleted; all checks ran in memory from the repo `.venv` with `PYTHONDONTWRITEBYTECODE=1`.

## Verdict: PASS

| Severity | Count |
|---|---:|
| **P0** (critical / blocking) | **0** |
| **P1** (major / must-fix) | **0** |
| **P2** (minor / advisory) | **6** |

Every v2.1.0 number I re-derived reproduces exactly, and I found no leakage, arithmetic bug or new P0/P1 regression. R2-P1-1 is closed on substance.

One part of your R2-P1-1 brief is not met: the Round-2 existence witness is cited only in the Findings, and none of the four code files mention it. I rate that P2 (R3-P2-1) because no code docstring makes a false claim any more. If you require the citation in code for closure, treat it as the one remaining condition.

## 1. Independent verification

| Check | Result |
|---|---|
| 11 provenance SHA-256 digests | 11/11 match the files on disk |
| `pytest` in platonic-manifolds | 41/41 pass (8 in `test_procrustes_gauge.py`), cache provider disabled |
| Protected files | `coherence_capital.py` and `sparse_coherence_capital.py` have no diff vs HEAD (`98d8467`) |
| Path leaks | 0 `<local-home>/` strings in platonic-manifolds source, tests or config |
| Pillar 1 fresh seeds | All 20 seeds (42711..42730) re-run; 20/20 per-seed records identical to the JSON |
| Pillar 1 code not retuned | Old seeds 42611..42630 under the current code reproduce the v2.0 log (arm means to ±0.01 pp rounding, same wins/ties/losses) |
| Pillar 1 statistics | 75 summary cells recomputed from per-seed data: 0 mismatches. Six deltas, win/tie/loss counts, raw p and Holm-6 all match |
| Pillar 1 outer-role raw p | My own tie-aware exact DP gives 6.599e-04, equal to the JSON and the Findings |
| Cache builder vs caches | Ran `build_or_load_trigram_stats` and `build_or_load_atlas` with saving disabled. All three trigram caches and the atlas are **bitwise identical** to disk |
| Cache train-only | 119,085,169 train tokens, 115,590,082 trigrams; top-2000 selection has no tie at the cut-off |
| Upstream SPPMI | On-disk hash equals the CONV-012 receipt's `sppmi_dir_sha256` |
| Pillar 2 NLL, separate CPU float64 pipeline | Five arms plus relaxation rescored: all exact to 6 d.p. (e.g. Procrustes 6.420664 / 614.41, relaxed 6.391981 / 597.04); per-chunk diff ≤ 5.9e-07 |
| Pillar 2 statistics | 10 Wilcoxon contrasts recomputed with scipy from per-chunk NLLs: 20/0, p = 1.907e-06, Holm-10 1.907e-05 |
| Pillar 2 partition | 60 articles, 20 chunks, 2,891 blocks each in exactly one chunk, 277,498 transitions, 0 EOS in triples |
| Pillars 3 and 4 point estimates | Fresh GPT-2 and Qwen extraction, my own raw and shift-removed scorers: 0 mismatches across about 400 values |
| Pillar 4 canonical per-stratum removal | Matches the JSON for all 8 composers, 4 strata and both LLMs, and matches Round 2's orientation-correct table |
| Shift-removal sanity | Shared-shift-only simulation scores 50.3% under the canonical per-stratum scorer |
| Bootstrap p-values | All 91 Pillar 3 rows and 10 Pillar 4 rows reproduce exactly (delta, CI, p, Holm). An independent 400k-draw sign-flip agrees |
| Probe overlap | 0 / 0 hits for all 350 strings under two normalisations of my own; a positive control passes |
| Findings vs JSON | Every table cell, delta and p-value in all four pillars matches to the stated rounding, apart from R3-P2-3 |
| Findings vs calibration receipt | Every quoted sweep value matches, apart from R3-P2-2; locked hyperparameters are identical in both JSONs |
| v2.0 vs v2.1 logs | Pillar 2 and Pillar 3 lines are identical; only the Pillar 4 shift-removed columns changed |

Not verified:
- **"Never touched" for the new seeds.** Nothing contradicts it and the code was not retuned, but a single log cannot prove a negative.
- **Calibration.** I did not re-run it; the receipt predates Round 2 and its hash matches the JSON.
- **Count models and five Pillar 2 arms.** Not rescored this round. The count-model NLLs equal the values recomputed in Rounds 1 and 2; the five arms' contrasts were recomputed from JSON per-chunk values.
- **The "2,551 zero-`sorry` nodes" claim.** I did not build the Lean file.
- I did not run `agent_context_sync.sh` or `agent_registry_check.sh`, to keep the session read-only.

## 2. Disposition of Round-2 findings

| R2 item | Disposition | Evidence | Residual |
|---|---|---|---|
| **R2-P1-1** abelian collapse is not a commutativity result | **CLOSED** (substance) | Findings lines 54, 79 and 99 scope the comparator as closed-form fitting in a fixed Schur/eigenvector heuristic basis, not jointly optimised, and cite the 93.43% (min 86.36%) witness. The false "jointly fitted / refines" wording is gone from all code. | R3-P2-1 |
| R2-P2-1 Pillar 4 shift removal | **CLOSED** | Probes stay in canonical orientation; removal is per 25-pair stratum; independent recomputation matches. The "Counterbalancing moved…" sentence is gone. | R3-P2-6 |
| R2-P2-2 "all 6 pass" | **CLOSED** | Now "5 of 6 favour hero; 1 significant deficit"; floor contrast marked; cause stated as an untested hypothesis. | None |
| R2-P2-3 raw p typo | **CLOSED** | Table shows 6.599e-04, equal to the JSON. | None |
| R2-P2-4 "fresh / untouched / confirmatory" | **CLOSED** | New Pillar 1 seeds; Pillars 2–4 labelled post-audit re-evaluations. | None |
| R2-P2-5 Pillar 3 overstatement | **CLOSED** | Reworded to "preserves the recurrence order signal". | R3-P2-4 |
| R2-P2-6 bootstrap floor | **CLOSED** | 10,000 draws; floor reported as "≤ 0.0007"; per-table Holm scope stated. | None |
| R2-P2-7 no cache builder or hashes | **CLOSED** | Builder reproduces all four caches bitwise; four cache hashes and the builder hash are recorded. | None |
| R2-P2-8 grid edges | **CLOSED by disclosure** | Edges for γ, zero-prior `lam_rel`, `ridge_unit_rot` α and the 4- vs 5-point grids are disclosed; grids were not extended. | R3-P2-2 |
| R2-P2-9 vacuous overlap check | **CLOSED** | Punctuation-normalised check in code; 0 / 0 confirmed independently. | None |
| R2-P2-10 "0 sweep-level decreases" | **CLOSED** | Claim removed; replaced by 6,237 accepted updates and mean gain. | None |
| R2-P2-11 stale wording and literals | **PARTIALLY CLOSED** | Library and test docstrings, the "ZERO labels!" comment and the hard-coded JSON flags are fixed. | R3-P2-6 |
| R2-P2-12 provenance hygiene | **PARTIALLY CLOSED** | Log has UTC start and end timestamps; split handling is disclosed. | R3-P2-5 |

## 3. Open items

**P0: none. P1: none.**

| # | Finding | Where | Fix |
|---|---|---|---|
| R3-P2-1 | The Round-2 witness is cited only in the Findings. The four code files scope the basis correctly (or are neutral) but never mention the 93.43% result. | `organ4_pillar1_r_super_npd.py:18-20`, `:163-165`, `:529-530`; `bench…py:7-10`; `procrustes_gauge.py:126-131`; `test_procrustes_gauge.py` | Add one sentence citing the witness to the Pillar 1 module docstring and the bench header |
| R3-P2-2 | The Procrustes α grid is misquoted as `[0.20, 0.30, 0.40, 0.45, 0.50]`. The receipt and script use `[0.25, 0.35, 0.40, 0.45, 0.55]`. The selected 0.45 is interior either way. | Findings line 120; `calibrate…py:380` | Correct the grid |
| R3-P2-3 | Direct-negation shift-removed range is given as 63.3%–80.0%. On Qwen the minimum is 56.7% (`cc_ordered_uv_unif`), as the Findings' own table shows. | Findings line 68 vs line 207 | State 56.7%–80.0%, or say the range is GPT-2 only |
| R3-P2-4 | "Every other operator family degrades it significantly on both LLMs" quotes Procrustes-vs-X tests, not identity-vs-X. Tested directly, identity vs abelian on Qwen is +8.0 pp, p = 0.020 (Holm-6 0.061). The other three families hold on both LLMs. | Findings lines 64, 193 | Say the gaps are relative to Procrustes, or add the identity contrasts |
| R3-P2-5 | Every audited artifact is still untracked in both repos, so the digests tie to no commit. There is still no calibration run log. | both repos | Commit; log the next calibration run |
| R3-P2-6 | Stale "counterbalanced" wording survives in a docstring and a comment. | `organ4_compositional_probes.py:5`; `bench…py:1224` | Reword |

Notes below P2:
- One of the 2,000 operator slots has zero train trigrams, so 1,999 operators are fitted and one uses the fallback.
- The upstream SPPMI file is not among the 11 digests, though its hash matches the CONV-012 receipt.
- The "leave-one-out" centring is ordinary within-stratum centring scaled by n/(n−1), so the sign is identical.

## 4. New P0/P1 check

I found no new P0 or P1.
- **v2.1 changes:** the fresh seeds, per-stratum scorer, 10,000-draw bootstrap, normalised overlap check and cache builder do what the Findings say.
- **No test leakage into calibration:** the benchmark hyperparameters are identical to the val-only receipt.
- **Honest negatives intact:** the Pillar 4 null and the Pillar 3 retrieval loss to identity both stand under independent recomputation.

The session ran in plan mode with no approval tool available, so this report is the deliverable; a compact copy of the verdict is in the plan file at `<HOME>/.claude/plans/you-are-performing-round-effervescent-meadow-of-c042b761-c78e-4890-83be-54625ef3d9c9.md`.
