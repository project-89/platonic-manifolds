# Claude Fable 5.2 Multi-Round Pre-Run Adversarial Audit — EXP-NEXT-17 (`v1.0.0 → v2.1.0`)

**Final Pre-Run Status:** **PASS (`0 P0 / 0 P1 / 0 P2`)** — All Round-1 (`3 P0 / 9 P1 / 9 P2`) and Round-2 (`0 P0 / 1 P1 / 8 P2`) findings verified closed; cleared to git-lock and launch strictly blind 20-fold `confirmatory_20fold_v21`.

---

## Part I — Round-3 Final Pre-Run Sign-Off Audit (`v2.1.0`, Verbatim)

# Round-3 Final Pre-Run Sign-Off Audit — EXP-NEXT-17 (CONV-023, v2.1.0)
**Auditor:** Claude Fable 5.2 · **Date:** 2026-12-01 · **Mode:** Read-Only Round-3 Pre-Run Sign-Off Audit

## Overall Verdict: PASS

All 9 R2 findings are closed in the files on disk. Cleared to git-lock and launch `confirmatory_20fold_v21`, subject to the three lock-commit conditions below. No files were modified, created, or deleted.

## Severity Table

| Severity | Open | Notes |
|---|---|---|
| `P0` | 0 | — |
| `P1` | 0 | `R2-P1-1` closed |
| `P2` | 0 | `R2-P2-1..8` closed |
| `P3` (non-blocking) | 7 | Listed below; none requires a pre-run edit |

## R2-to-R3 Closure Table

| # | R2 finding | Status | Evidence |
|---|---|---|---|
| 1 | **R2-P1-1** Seed disjointness | **CLOSED** | `derive_seed` re-implemented independently: 8,636/8,636 seeds match. Dry `1,462` / conf `7,174`, all unique, `0` cross-mode overlap, min seed `234,621`, max `1,999,513,396`. `verify_seed_disjointness()` runs in `main()` before any ruler or family and raises on failure. Receipt shows runtime ledger `1,462` drawn = exact enumeration. `test_exp17_v21_seed_disjointness` passes. Prereg §0.2 discloses the overlap and the fix. Receipt SHA locks match disk: prereg `3eb40a0acd0d4161`, bench `f37772c78dc14a22`, module `079f75fb80e838dd`. |
| 2 | **R2-P2-1** Step-0 cold start | **CLOSED** | `_run_living_episode_goc` loads the 2 burn-in anchors (rows 60–61 of the orthonormal key basis) before `metriplectic_load_entity` and step 0. v2.1 receipt: single-lit `1,440/1,440` on all 4 arms (v2.0: `0.988`). `Before_Empty` per fold: `c4_chi = 0.0`, `c2_n_segments = 0`, `c4_adj = 1.0` (v2.0 `c4_chi` was `57.35`). |
| 3 | **R2-P2-2** Preserved receipts | **CLOSED, pending lock commit** | Both receipts exist under `receipts/`; v2.0 hash is `5342a1aab23fbc2a…`. They are not git-ignored, but the whole EXP-17 directory is still untracked, so they become tracked only in the lock commit. No EXP-NEXT-17 audit exists under `audits/` yet. |
| 4 | **R2-P2-3** Family 1 wording | **CLOSED** | Prereg §0.3, the §3 Family 1 header, the bench docstring and `blindness_status` all say non-blind re-evaluation of the frozen problem set, donor traces and `seed = 16101` organ. Code agrees: `16101` is the only literal seed in the bench; bodies, distractors and cue noise come from keyed ledger seeds. |
| 5 | **R2-P2-4** Effective chance | **CLOSED** | §1.3 states rank ≤ `3, 13, 4, 2` and per-arm control calibration. This matches the code: the ridge solution's range is spanned by the train target embeddings. |
| 6 | **R2-P2-5** Full-file AST audit | **CLOSED** | `verify_zero_argmax_in_c0_callchain_ast()` scans the cleanup function and all of `d433_body.py`. Re-ran it: 1,612 lines, `0` hits, 4 required methods present, pin `56193cd21d89214a` matches. `d433_body.py` imports only `d433_data` (also pinned), NumPy and stdlib. |
| 7 | **R2-P2-6** Dense-vs-QR test and `C5` ruler | **CLOSED** | Same-probe dense-vs-QR parity `< 1e-12` in D=200 is in the test file and passes; the function docstring says `< 1e-12`. The `C5` ruler in code and receipt is `64 / 32 / 6×60 / lags 6 / n_folds 3 / n_perm 25`, with `pos_dR2 = 1.013` (pass) and `neg_dR2 = −0.003` (reject). |
| 8 | **R2-P2-7** Dry-run limits | **CLOSED** | Prereg §0.2 discloses `p ≥ 0.125`, `n_perm = 9`, and that `H3c` dry-run remarks concern only the sign of `dR2`. Receipt agrees: `0/9`, minimum `p_raw = 0.125`. |
| 9 | **R2-P2-8** Six nits | **CLOSED** | Zero internal reuse (1,462 unique). Ruler defaults are `42001` / `42003`; test seeds are `42001–42018` or single digits. `compute_soi_index` is gone from the module docstring. `git_head_foundation` is recorded (`29c5840f9`, matching the superproject pin). `gap_steps = 12` and `n_fast_registers = 32` are in the prereg table and match effective values. `scored_vocab_size` is read from `scores.shape[0]` / `P_arr.shape[1]`; receipt shows `[50257]` for all 3 families. |

The requested test command gives `15 passed`.

## Checks beyond the R2 list

- **Confirmatory ledger equality will hold.** The enumeration is `34 + 357·n`, giving `7,174` at n=20. The only data-dependent draw count is Family 1 cleanup (9 per fold), and all 20 EXP-NEXT-16 folds have exactly 9 test problems. All 37 `(family, site)` call-site pairs in the bench are enumerated.
- **No stream collisions through callee offsets.** Callees still add small offsets to the seed they receive (up to +23). I scanned effective seed ranges with a conservative +64 window: `0` overlaps cross-mode and within either mode. Headroom above offset-using sites is at least `915`.
- **No local-path leaks** in the prereg, bench, module, tests or either receipt.
- **Dry-run receipt shows 18/19 audits.** The single failure is `git_clean_platonic_manifolds`, which cannot pass before the lock commit.

## Non-blocking P3 notes

1. **Prereg overstates the offset removal.** "All additive integer offsets are permanently eliminated" is true at bench call sites only, and `verify_seed_disjointness()` checks base seeds only. No actual overlap exists (see above).
2. **Loose seed bound.** Prereg says `[100_000, 2_100_000_000]`; the reachable maximum is `2,000,099,999`.
3. **Dead constant.** `CLEANUP_GAP_STEPS = 12` in the bench is never passed; the module hard-codes `gap_steps=12`, so the prereg value is still correct.
4. **Seed test can pass vacuously.** It returns silently if the bench or `../foundation` is missing, and it does not pin `1,462 / 7,174`.
5. **Parity test mirrors the QR path.** It re-implements the algebra inline because the production function draws its probe internally; I confirmed the two are the same computation.
6. **AST ban list is name-level.** The full-file list excludes `max` / `min` / `nonzero`, and `d433_body.py` contains `np.max(p_after)` (l.679) and `np.nonzero(lit_write)[0]` (l.911). This is consistent with the pre-registered list, and the file is unchanged since R2.
7. **No crash-safe partial receipt.** Family 1 and 2 summaries print before Family 3 runs, and Family 3 has an unguarded `np.stack` if a fold discovers zero operators (dry-run operator F1 was `1.0` on every fold). Tee stdout to a log, and if the run crashes, report it as-is rather than re-running silently.

## Clearance

**Cleared to git-lock and launch `confirmatory_20fold_v21`**, on these conditions:

1. **Do not edit the three locked files in the lock commit** (prereg, bench, `zero_nn/goc_battery_and_mouth.py`). Any byte change voids this sign-off and needs a fresh `--dry-run` receipt; that includes fixing the P3 wording, which I recommend leaving to this audit record.
2. **Commit everything so the tree is clean.** That means the 3 modified tracked files, the new module and test, the EXP-17 directory including `receipts/`, `audits/OPUS_AUDIT_PAPER6_2026-12-01.md`, `papers/06_cross_company_stage_s3_transplant/`, and the R1/R2/R3 audits. The audits are needed to make the prereg's "archived under `audits/`" statement true. The bench hard-aborts on a dirty tree before drawing any seed, so a miss here is safe.
3. **Leave `../foundation` untouched for the duration of the run.** It currently has 3 untracked entries, none under `experiments/lm_core/`; the pre/post snapshot audit will catch any change.

One expectation to carry into the run: the dry-run `Transplanted_NonAbelian` `c5_t0_dr2` was negative on 3 of 4 folds (`−0.187, −0.017, −0.118, +0.014`). `H3c` may well fail, and the prereg already commits to reporting that as an honest null.

---

## Part II — Round-2 Pre-Run Adversarial Audit (`v2.0.0`, Verbatim)

# Round-2 Pre-Run Adversarial Audit — EXP-NEXT-17 (CONV-023, v2.0.0)
**Auditor:** Claude Fable 5.2 · **Date:** 2026-12-01 · **Mode:** Read-Only Round-2 Pre-Run Audit

## Overall Verdict: CONDITIONAL PASS

**Not cleared to git-lock or execute `seed = 18000` as-is.** 20 of 21 R1 items are closed; P0-1 is only partially closed. The dry-run and confirmatory seed blocks are not disjoint: 12 of the 120 Family 3 confirmatory test-episode scripts are bit-identical to scripts already executed in the `seed = 17900` dry run. I re-grade that residual as P1 because no confirmatory outcome was computed. If your rubric treats any unclosed fragment of an R1 P0 as P0, read this as FAIL-until-fixed; the required action is the same.

Audited artifacts (SHA-256 prefixes, all matching the dry-run JSON's `sha256_locks`):
- prereg `aa69cc8e8b49c1ce`
- bench `925b207a98530d89`
- `zero_nn/goc_battery_and_mouth.py` `24ff76b1259808ea`

## Severity Table

| Severity | R1 items | R1 closed | Open after R2 |
|---|---|---|---|
| P0 | 3 | 2 closed, 1 partial | 0 (residual re-graded to P1) |
| P1 | 9 | 9 | **1** (R2-P1-1, lock-blocking) |
| P2 | 9 | 9 | 8 new, non-blocking |

## Lock-Blocking Finding

### R2-P1-1 — Seed blocks overlap (residual of R1 P0-1)

Every RNG is seeded as `seed_base + offset`, and the offsets span about 10,600 while the two bases differ by only 100.

- **Spans:** dry-run derived seeds cover [17910, 28168]; confirmatory covers [18010, 28588].
- **Shared seeds:** 176 integer seeds appear in both modes; 72 (seed, call-site) pairs are same-purpose.

| Call site | Formula | Dry-run (17900) | Confirmatory (18000) | Material? |
|---|---|---|---|---|
| Family 3 test-episode script (`rng_ep`) | `S + 700 + 50·fold + ep` | fold 2 → 18700–18705; fold 3 → 18750–18755 | fold 0 → 18700–18705; fold 1 → 18750–18755 | **Yes** |
| Family 2 cleanup-ring body | `S + 500 + 100·fold + 50·dom + story` | folds 1–3 | folds 0–2 (60 seeds) | No (ring ODE noise only) |

- **What is shared:** `rng_ep` alone fixes the initial `D4` state, the filler/operator pattern, the clause at each of 60 steps, and the full ground-truth state path. Confirmatory folds 0–1 therefore reuse the test inputs of dry-run folds 2–3, whose per-fold metrics are in the dry-run JSON.
- **What differs:** the discovered organ, Haar controls, train episodes, step keys and body seeds. Outcomes are correlated with the dry run, not pre-observed.
- **False statements in the prereg as written:** "100% strictly blind", "completely unseen fresh block", "`120` unseen living episodes", and "(4 folds, disjoint)".
- **How this was established:** integer arithmetic on the seed formulas only. I drew nothing from any confirmatory seed.

**Required fix:**
1. Make the two derived spans disjoint. Either move one base so the spans are disjoint from each other and from every previously executed block, or (better) derive each stream from `np.random.SeedSequence([base, family, call_site, fold, …])`.
2. Add a machine-checked guard: a pre-flight assertion and unit test that enumerate every derived seed for both modes and require an empty intersection. `check_seed_disjointness.py` in the `d433` study directory of `../foundation` is a precedent.
3. Re-run the dry run so its `sha256_locks` match the files to be locked. Keep the current 17900 receipt; do not overwrite it.
4. Amend the prereg revision history to disclose this overlap and its fix.

The EXP-NEXT-16 bench also has a per-story seed (`16900 + 100·fold + 50·dom + story`) that reaches 18,859 for 20 folds, so plain offset arithmetic will keep leaking across blocks.

## R1-to-R2 Closure Table

| R1 item | Status | Evidence |
|---|---|---|
| **P0-1** blindness | **PARTIAL** | Base seeds differ; dry-run JSON has `seed = 17900`, mode `dry_run_4fold_seed17900`, and zero occurrences of "18000". Family 1 is labeled non-blind in prereg §0/§3 and in the JSON `blindness_status`. Revision history is disclosed with no outcome numbers quoted. **Derived seed blocks overlap → R2-P1-1.** |
| **P0-2** `H3c` | CLOSED | `H3c` is a 3-way IUT on `c5_t0_dr2` (vs 0, vs Empty, vs Abelian). The `C5` ruler gates on `dR2` (dry run: planted 0.995 pass; decoupled −0.003 reject while its `R2_full` is 0.973). The dry run fails directionally: transplanted `dR2` is negative in 4/4 folds, mean −0.049, IUT p = 1.0. `C5b` runs for all 4 arms through `mouth_full_vocab_distribution_batch` on the full atlas. |
| **P0-3** 9 hypotheses | CLOSED | Nine distinct contrasts, none algebraically forced. Algebraic zeros appear only in `algebraic_identities_reference` (dry run: Empty 0.0, Abelian 1.1e-14). `H3b` vs Random-Haar is empirical but a weak bar (closure 0.95 vs 0.002). |
| P1-1 full vocab | CLOSED | Atlas loads as (50257, 256). All three families pass the full `Z_cc`; `mouth_slice_distribution` is not imported by the bench. |
| P1-2 headline + `1/K` | CLOSED | `H1a`/`H2a`/`H2c` use the uncleaned readout; prereg §1.3 discloses `1/K` after clean-up. See R2-P2-4. |
| P1-3 supervision | CLOSED | Prereg §1.2 discloses the train-only ridge readout. `sec_dom_train` is built from `train_probs` only; `audit_diagnostics` appears only in a comment. |
| P1-4 per-arm Mouths | CLOSED | Family 1: 4 arms. Family 2: 5 fits, with order-shuffled reusing the gated organ's Mouth (same organ). Family 3: each arm fits on its own living train episodes. |
| P1-5 real body | CLOSED | `_run_living_episode_goc` calls `present_and_learn` then `query_recall` every step. Dry-run single-lit rate is 0.988 over 1,440 races per arm. See R2-P2-1. |
| P1-6 Haar | CLOSED | `exp15._haar_so` at all three call sites. Verified: orthogonality error 6e-15, det = +1, sign-corrected QR. |
| P1-7 frozen guard | CLOSED | Guard sits inside `center_renorm` before normalization. Ruler gives `neg_segments = 0`; the test asserts exact zeros. On real Empty-arm data the guard is bypassed (R2-P2-1), though that arm still fails `C2`/`C4`. |
| P1-8 `C1'` parity | CLOSED | Ruler and arms both call `run_c1_shape_battery(k=8, n_sub=48, n_rep=3, n_null=10, min_pass=2)` on (360, 64) clouds; JSON `instrument_params` match, `amp_scale = 2.0`. |
| P1-9 AST, pins, snapshot, tests | CLOSED | AST audit reproduced: 4 functions, zero hits. 14 locks and 11 pins recomputed and matched. `lm_core` snapshot is taken before the `d433` import; `git -C ../foundation status` is compared pre/post. 14 tests pass. See R2-P2-5/6. |
| P2-1 `n_perm` | CLOSED | `GOC_C5_N_PERM = 25` on both `T0` and `T2`; 9 in dry run, disclosed. |
| P2-2 Wilcoxon wording | CLOSED | Matches the code: ties dropped at \|d\| ≤ 1e-12, `2^m` enumeration, directional gating. Verified n = 20 all-wins gives p = 1.907e-6 = 2/2²⁰. |
| P2-3 unified Family 3 | CLOSED | Three families, three hypotheses each. |
| P2-4 scale notes | CLOSED | Prereg §2 ruler 3 states the 4D-vs-50,257 and smooth-vs-discrete caveats. |
| P2-5 `C3'` separated | CLOSED | `passing_rulers_valid` excludes `C3'`. Dry run: plane `K_hat` 0.37, cylinder 0.83 → `RULER_FAILED_WITHHELD_PER_GOC_V31`. |
| P2-6 clean-git abort | CLOSED | `RuntimeError` is raised before any computation when dirty and not `--dry-run`. The post-run check happens before the results JSON is written, and the results path is not gitignored. Untracked files count as dirty, so `papers/06_cross_company_stage_s3_transplant/` must also be committed or ignored first. |
| P2-7 deps and pin | CLOSED | `mouth = ["tokenizers>=0.15"]`; `d433_data.py` pin `3bf648353c5540cc` matches disk. |
| P2-8 neutral `C1'` | CLOSED | Prereg calls it a "neutral diagnostic". |
| P2-9 missing-op steps | CLOSED | Returned by the module and recorded as `c3b_missing_op_steps` (dry run: 0 for three arms, 144 for Empty). |

## Independent Verification Checklist

| Check | Result |
|---|---|
| `git diff --stat 9d57bf2 -- zero_nn/` | Only `zero_nn/__init__.py` (+43/−1); all 16 earlier modules untouched |
| Other tracked diffs | `pyproject.toml` (0.12.0 + `mouth` extra); `tests/test_living_mind_organ_transplant.py` version assert relaxed to ≥ 0.11.0 |
| Requested pytest command | 14 passed in 3.91 s |
| SHA-256 recomputation | 9 file locks: JSON = disk. 5 EXP-NEXT-16 cache files = tracked EXP-NEXT-16 JSON |
| Dry-run audits | 17/18 true; only `git_clean_platonic_manifolds` false (expected, tree is dirty) |
| Dry-run invariants | Orth 1.0e-14, det 1.5e-14, Noether 1.7e-15, Abelian commutator 5.7e-15 |
| `D4` closed words | All 6 are identities on all 8 states; action is non-Abelian |
| Thin-QR holonomy | Same-probe dense vs thin-QR difference ≤ 2.8e-13 (D up to 50,257, including rank-deficient loops). Actual function mean 0.1204 vs dense Monte Carlo 0.1199 ± 0.0006 |
| `C5` at arm configuration (64-d OWN, 32-d OTHER, lags 6, 6×60, `n_perm = 25`) | Planted signal: `dR2` 0.85–1.03, passes. Decoupled: −0.02 to −0.06, rejects |
| Recall call-chain helpers | No selection primitives in `present_and_learn`, `_map_sensory`, `_map_value`, `in_use_mask`, `key_trace_norms`, `_current_fam_bar`, `_step_homeostatic_h_bar`; one diagnostic-only `np.max` in `_run_decoupled_gap_ode` |
| Path leaks | None in module, tests, bench, prereg or dry-run JSON |
| Read-only compliance | `git status` identical before and after in both repos; instrument checks used arbitrary seeds ≥ 5,550,001 |

The `C5` check also shows `H3c` can pass and can fail. Its null sits near −0.04, which is where the dry-run transplanted (−0.049) and Empty (−0.042) arms land.

## Remaining P2 Findings (non-blocking)

- **R2-P2-1 — Cold-start zero-lit recall at step 0 (Family 3).**
  - On arbitrary seeds, 19 of 24 episodes return `n_lit = 0` and a zero vector at the first living step, and never later. This matches the dry run's 17 failures in 24 episodes.
  - The zero state gives a uniform Mouth and a surprisal of exactly ln 50,257 = 10.82 in all four arms at the same steps.
  - No confirmatory outcome is affected: it cancels exactly in `H3a` paired differences, the AR-lag mask drops it from `C5`, and `H3b` does not use recalled states.
  - It does inflate every reported surprisal mean by about 0.13 nats, and puts each episode's step 0 into the `C5b` steering set (`OWN[::12]`).
  - It also un-freezes the Empty arm, so the P1-7 guard never fires on real data and Empty's `c4_chi = 57` is an artifact.
  - Recommend disclosing it and pre-registering the handling (burn-in recall, or masking non-single-lit steps).
- **R2-P2-2 — Receipts not preserved.** `.gitignore` rule `experiments/*/cache/` excludes the dry-run JSON from the lock commit. The v1.0.0 `seed = 17000` receipt and the R1 audit are not in the tree. Force-add or relocate the receipt, record its SHA in the prereg, and archive the R1/R2 audits verbatim.
- **R2-P2-3 — Family 1 wording.** Problems, donor traces and the `seed = 16101` organ are frozen, but bodies, distractors and cue noise are re-simulated with new seeds (`S+200+fid`, `S+700+fid`). "Frozen EXP-NEXT-16 trajectories" overstates it.
- **R2-P2-4 — Effective chance of the uncleaned readout.** Each ridge Mouth has rank ≤ the number of distinct train target words per slot (3, 13, 4 or 2). The uncleaned readout is therefore also far from `1/50,257` chance; the Empty arm's 88.9% top-5 in Family 1 shows this. The per-arm controls calibrate the tests correctly; one sentence in §1.3 should say so.
- **R2-P2-5 — AST audit is not transitive.** It inspects 4 functions, while the executed chain also includes the helpers listed in the checklist. The claim holds; the "full call chain" wording is slightly ahead of the coverage.
- **R2-P2-6 — Test and ruler gaps.**
  - The thin-QR test asserts only `mean_angle > 0.02` and the great-circle null; there is no dense-vs-QR parity assertion.
  - The docstring's "< 1e-14 parity" should be about 1e-12.
  - The `C5` ruler (8-d, lags 4, `n_perm = 19`) is not matched to the arm instrument the way `C1'` is; add the arm-configuration case.
- **R2-P2-7 — Dry-run structural limits.**
  - With 4 folds the minimum exact p is 0.125, so 0/9 is guaranteed.
  - With `n_perm = 9`, `pass_a` can never be true.
  - The evidence that `H3c` fails is the sign of `dR2`, not the scorecard; say so in the prereg.
- **R2-P2-8 — Nits.**
  - 567 integer seeds are reused across call sites within confirmatory mode (e.g. 18700 serves three purposes).
  - Tests and defaults hard-code 18001/18003 inside the confirmatory integer range (synthetic rulers only).
  - The module docstring cites a nonexistent `compute_soi_index`.
  - `../foundation` HEAD (`931edd0f8`) is not recorded in the payload and differs from the handbook's pinned `e84238aae`; only file hashes are pinned.
  - Clean-up `gap_steps = 12` and Family 2 `n_fast_registers = 32` are missing from the prereg table.
  - `scored_vocab_size` is `Z_cc.shape[0]` restated, not measured from the scoring calls.

## Conditions to Lift to PASS

1. Fix R2-P1-1 (disjoint or keyed seed derivation, plus the machine-checked disjointness assertion).
2. Re-run the dry run under the final bench and keep both receipts.
3. Amend the prereg: disclose the overlap and fix, and correct the four blindness statements.

The P2 items are worth folding into the same revision, since the prereg and bench hashes change anyway.

*Plan mode was active for this session: nothing was modified, and this report is the deliverable (no plan file was written).*

---

## Part III — Round-1 Pre-Run Adversarial Audit (`v1.0.0`, Verbatim)

# Pre-Run Adversarial Audit — EXP-NEXT-17 (CONV-023)
**Auditor:** Claude Fable 5.2 · **Date:** 2026-12-01 · **Mode:** Read-Only Pre-Run Audit

## Overall Verdict: FAIL

Do not git-lock or launch the 20-fold run yet. The Family 1/2 pipelines are free of test-label leakage and the statistics code is correct. The blockers are that 4 of the 20 confirmatory folds are already unblinded, and that most Family 3/4 hypotheses either cannot fail or use an endpoint that does not measure the claim.

Paths are relative to `platonic-manifolds/`. "module" is `zero_nn/goc_battery_and_mouth.py`, "bench" is `experiments/exp_next_17_stage_s3_living_mind_mouth_and_goc/bench_exp_next_17_mouth_and_goc.py`, "prereg" is `PREREGISTRATION_EXP_NEXT_17_EXEC.md` in the same directory.

## Severity Table

| Severity | Count | Meaning |
|---|---|---|
| P0 | 3 | Blocker: must fix before lock |
| P1 | 9 | Significant methodological / parity / framing defect |
| P2 | 9 | Minor polish / clarity |

## Independent Verification Checklist

| Check | Result |
|---|---|
| `git diff --stat 9d57bf2 -- zero_nn/` | Only `__init__.py` changed (+41/−1); 16 earlier modules untouched |
| Version parity (`pyproject.toml`, `__init__.py`) | Both `0.12.0`; 19 new exports match `__all__` |
| Requested pytest run (cache provider disabled to stay read-only) | 13 passed in 126 s |
| Family 1/2 Mouth fit and prototypes use train data only | Confirmed; no test states or test labels reach the fit |
| `speak_organ4_50k_mouth` scores all tokens | Confirmed; atlas is 50,257 × 256, no whitelist in Families 1/2 |
| Exact Wilcoxon vs `scipy` exact (6 tie-free n=20 draws) | Identical p-values; 20/20 wins gives 2/2^20 |
| Holm-3, IUT max-p, directional gating, bootstrap seeds | Correct and deterministic |
| 12 hypotheses: prereg subtests vs bench subtests | Structure matches for all 12 |
| VR H1 exactness, sphere transport, GCV ridge, episode-wise CV | Mathematically correct; no leakage inside C5 CV |
| D4 closed words are true identities | Confirmed against `_prose_d4_apply` |
| Four GoC arms: step budgets and seeds | Identical scripts and common random numbers |
| Confirmatory-config rulers (never run by the dry-run) | I ran them: valid, about 100 s |
| Dry-run JSON hashes vs current files | All match; dry-run reflects the audited code |
| Absolute-path leaks; repo modified by this audit | None; `git status` unchanged |
| GoC fidelity vs reference `c1_shape.py` etc. | Not verified: `geometry-of-consciousness/` is not checked out |

## P0 Findings

**P0-1. Confirmatory folds 0–3 are already unblinded, and the prereg was edited after a dry-run existed.**
- Bench line 1308: `n_folds = 4 if args.dry_run else 20`. Fold seeds are the same in both modes (`17300 + fold_idx` line 621, `17600 + fold_idx` line 950, `range(n_folds_eval)` line 449). The dry-run is therefore exactly folds 0–3 of the confirmatory run.
- Timestamps: `cache/dry_run/` was created 21:07:33, the prereg was last edited 21:09:15, the bench 21:09:32, and the current JSON was written 21:11:45.
- The prereg quotes observed outcomes: "`Before Empty R=I`, `0.0000`", "saturates at `adj ~ 1.0`", "noisy `dR2`", "Random Haar raw-holonomy spoofing". I cannot tell which lines changed after 21:07.
- Prereg line 39 claims "ZERO Tuning on `seed = 17000`". That is not true as it stands.
- Family 1 additionally reuses the EXP-NEXT-16 test set, which was fully unblinded in that experiment.
- **Fix:** give dry-run mode a disjoint seed block, move the confirmatory folds to an unseen block, and correct line 39. Either generate fresh Family 1 problems or label Family 1 a non-blind re-analysis.

**P0-2. H4b's endpoint (`R2_full`) does not measure self-access and fails the module's own negative ruler.**
- Bench lines 1226–1228 test `c5_t0_r2_full`, which includes the `OTHER` and autoregressive predictors. The protocol statistic, and the one Ruler 4 calibrates, is `dR2`.
- On the ruler's decoupled-OWN negative arm I measured `R2_full = 0.986` with `dR2 = −0.002`. A system with no self-access scores near-perfect on the H4b endpoint.
- Dry-run: the transplanted arm has `dR2 = −0.039` (base model 0.806 beats full model 0.767). Random Haar has the highest `dR2` (+0.109). `c5_t0_pass = 0` in every arm.
- The steering subtest (line 1229) compares the transplanted arm only to its own random directions. In the dry-run it also "passes" for the frozen Empty arm (|z| = 3.84) and Random Haar (|z| = 5.10). The probe is a linear fit of a function of the same deterministic Mouth it then steers.
- **Fix:** make `dR2` with its permutation test the confirmatory endpoint and compare steering across arms, or demote H4b to exploratory.

**P0-3. H3a, H3b and H4a cannot fail against their stated controls, and H4c adds nothing.**

| Dry-run arm mean | Transplanted | Empty | Abelian | Random |
|---|---|---|---|---|
| C2 non-zero winding | 1.54 | 0 | 2.54 | 2.13 |
| C4 `pass_i` | 1.00 | 0 | 1.00 | 1.00 |
| C4 chi | 0.062 | ~1e-17 | 0.062 | 0.038 |
| C3a angle | 0.0176 | ~1e-9 | 0.0162 | 0.0579 |
| C3a SOI | 2.0e-5 | 0 | 1.7e-5 | 2.2e-4 |
| G_hol | 2.86 | 0 exactly | 6e-15 | 0.009 |

- H3a and H4a (bench 1199–1203, 1221–1224) test only against Empty, which is frozen. Any moving trajectory passes; the Abelian and Random controls score as high or higher.
- The C4 pass comes from the script design: bench line 1022 (`if t % 2 == 0`) makes every odd step a filler, so half of adjacent states are duplicates and alignment is about 0.45 in every moving arm.
- H3b: `G_hol = mean_comm * max(0.0, mean_lc)` (module line 585). It is exactly 0 for Empty (empty dict) and at most 1e-13 for Abelian, which audit 7 itself enforces. Over 200 random draws it was exactly 0 in 84% of cases.
- H4c (bench 1232–1234) repeats H3c's Random subtest and H1a's Random subtest on identical data, plus one factor of H3b.
- Under the repo's evidence tiers, the Empty and Abelian parts of H3b are algebraic identities, not measured results.
- **Fix:** test these metrics against Abelian and Random (the dry-run suggests several would fail, which should be reported), or move them to descriptive reporting. Drop H4c and state the true count of falsifiable hypotheses.

## P1 Findings

1. **Family 3/4 Mouth is a 256-token hand-built slice, not 50K.**
   - Bench line 915 builds `lex_ids` from the 6 D4 answer tokens plus `range(200, 450)`. Those 250 are mostly byte and sub-word fragments; only 14 are whole words of four or more letters.
   - At a prototype, true-direction probability is 0.673 on the slice versus 0.393 over the full vocabulary.
   - Prereg lines 29–32 say "+ `50K` Mouth" for every arm.
   - Audit 10 (bench 1426) reads hard-coded `"zero_candidate_list": True` literals (lines 571, 868) and ignores Families 3/4.
   - Fix: use the full atlas, or disclose the slice and make the audit a real check.

2. **"Open-vocabulary" overstates Families 1/2.**
   - After clean-up the input is exactly a prototype and the ridge interpolates (8/8 exact, top cosine 1.000000), so the Mouth is a lookup table over 6, 13 or 8 states.
   - From 2,000 random inputs only 106 distinct tokens were ever spoken, and 48% of utterances were pure domain words.
   - Controls score 11–14%, roughly 1/n_states, not the "0.002%" on prereg line 18.
   - Fix: state chance as 1/n_prototypes and make the uncleaned arm the headline open-vocabulary number.

3. **Mouth targets use train ground-truth domain labels.**
   - Bench lines 331 and 379 read `sector_to_majority_domain`, which exp15 line 840 marks "Post-hoc audit diagnostics ONLY (never fed to student!)".
   - It is train-only, so not test leakage, but it is supervised. Fix: disclose it in the prereg.

4. **Controls share one Mouth fit on the transplanted organ's prototypes.**
   - Bench lines 1009–1011 fit `P_dir` once for all four arms.
   - Control states leave that manifold, and forced unit-normalisation makes the Mouth confidently wrong: Random surprisal is 8.1 nats, worse than uniform over the slice (5.5).
   - Fix: fit each arm's Mouth on its own train-trajectory states with the same ridge, or report that as a sensitivity analysis.

5. **GoC trajectories never touch the oscillator body.**
   - Bench line 1063 reads `wire.z_work`, a plain matrix product; nothing in Families 3/4 calls `query_recall`.
   - Fix: stop describing these as "living steps", or route states through recall.

6. **`random_haar_so_d` is not Haar.**
   - Bench lines 219–223 omit the R-diagonal sign correction. I measured mean trace −4.38 (Haar expects 0) and determinant −1 before the fix in 400/400 draws.
   - Fix: reuse the correct `exp15._haar_so` (exp15 lines 503–508).

7. **Frozen-baseline values are amplified roundoff.**
   - `center_renorm` (module 62–66) divides ~1e-16 residue by 1e-12, so the `std < 1e-10` guards (module 432, 698) never fire.
   - Empty shows 11 "returning segments" and alignment 0.99999999766. The ruler's `np.ones` case is exactly zero and never exercises this path.
   - A perturbed run that happens to centre exactly would give chi ≈ 100 and flip H3a's `mean_diff > 0` gate.
   - Fix: test for a frozen trajectory before `center_renorm`.

8. **Prereg-to-code constant mismatches.**
   - Prereg line 45 fixes C1 at `N_SUB = 80, N_REP = 5, N_NULL = 15`; bench 1160–1163 uses 64/3/10 with `min_pass=2`.
   - The C1 ruler runs at dim 32, 5 reps, 12 nulls, `min_pass=4`, so it certifies a different instrument from the one applied.
   - Prereg line 24 says `amp_scale = 1.5`; the code default is 2.5 (module 365). The ruler also passes at 1.5, so this is parity only.

9. **Three audits do not verify what they are named for, and tests have gaps.**
   - The AST gate (bench 176–186) is evaded by `np.amax`, `nanargmax`, aliasing and `getattr`, and does not inspect the callee `query_recall`.
   - `all_12_sha_locks_verified` (line 1412) only counts non-empty strings. Atlas and tokenizer hashes are compared to nothing, and the trace manifest sits in the git-ignored cache.
   - `zero_writes_to_foundation` snapshots one study directory.
   - No test exercises `physical_c0_internal_cleanup` behaviour, `run_c4_poise_battery`, `run_c3a_fisher_holonomy_battery` or `svd_ridge_gcv_fit_predict`; all are imported and unused.
   - Fix: pin expected hashes against the tracked EXP-16 results, and add behavioural tests.

## P2 Findings

1. T2 runs with `n_perm=5` (bench 1132), so `p_perm` can never drop below 1/6. Only `dR2` is reported, but the prereg says 25.
2. "Exact 2^20" holds only with no zero differences; otherwise it is 2^m.
3. Families 3 and 4 use the same folds and arms but are split into two Holm-3 families.
4. The C3a angle and SOI shrink with ambient dimension (256-token slice) while the ruler is calibrated in 4 dimensions. C2 winding is calibrated on a smooth cycle but applied to 8-state jump sequences.
5. Audit 6 requires the C3' ruler to fail, and C3' is never computed on any arm. The failure itself is honestly implemented and documented.
6. The git-clean check runs at the end, results are written regardless, and untracked `papers/06_cross_company_stage_s3_transplant/` will trip it.
7. `tokenizers` is an undeclared dependency, `d433_data.py` is unpinned, and a pre-existing ignored `__pycache__` (16:43) sits in the foundation study directory.
8. The prereg's C1' expectation (Abelian triggers, finite group fails) is already contradicted by the dry-run: Abelian 0/4, transplanted 1/4.
9. Closure words silently skip undiscovered operator ids (module 581). The transplant test's version assertion was relaxed from `== "0.11.0"` to `>=`.

## Dry-Run Risk Notes (not defects)

- With 4 folds the minimum p is 0.125, so no pass path is exercised; 0/12 is expected.
- H1c is 3 wins to 1 loss (clean-up 0.33 vs raw 0.56 on fold 3).
- H4b's binding subtest is also 3 to 1.
- The clean-up abstain path fired zero times in every arm, including Random.
