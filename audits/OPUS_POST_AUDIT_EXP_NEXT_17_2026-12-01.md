# Claude Opus 5.5 Multi-Round Post-Run Adversarial Audit — EXP-NEXT-17 (`Findings v1.0.0 → v1.0.2`)

**Final Post-Run Status:** **PASS (`0 P0 / 0 P1 / 0 P2`)** — Execution receipt (`sha256: 72cdac06ff0914a7...`, `8/9` Holm-3 PASS + `1` candid honest null `H3c`, `19/19` mandatory audits PASS) independently verified untouched; all 13 R1 findings closed in `v1.0.1` and both R2 sign-off fixes (`R2-P1-1` `H3a` prose `19/0/1` & `R2-P2-1` `Random_Haar` 4-probe scope) applied cleanly in `v1.0.2`.

---

## Part I — Round-2 Post-Run Sign-Off Audit (`Findings v1.0.1`, Verbatim)

# Round-2 Final Post-Run Sign-Off Audit — EXP-NEXT-17 (CONV-023, Findings v1.0.1)
**Auditor:** Claude Opus 5.5 · **Date:** 2026-12-01 · **Mode:** Read-Only Round-2 Post-Run Sign-Off Audit

## Overall Verdict: CONDITIONAL PASS

All 13 Round-1 findings are closed and the receipt is unchanged. One P1 error is still in the text: the H3a win/tie/loss count is overstated in two narrative passages. The findings document's own tables report it correctly. There is also one new P2 that overstates what Random Haar matches. Both are text-only fixes: no re-run is needed and no receipt bytes change. Once the P1 is fixed, this becomes a full PASS.

## Integrity Checks
| Check | Result |
|---|---|
| Receipt SHA-256 | `72cdac06ff0914a79aeedd51…7cb8e3d81`. Matches the claimed prefix `72cdac06ff0914a7` and the full hash in the findings file (line 230). **Untouched.** |
| Working tree | Only the two expected untracked files. No changes to tracked files. |
| 5 tracked lock files vs commit `0417465` | prereg `3eb40a0a…`, bench `f37772c7…`, goc_battery `079f75fb…`, exp16 json `a36a06ad…`, transplant `3e9e51c3…`. All match. |
| `d433_body.py` / `d433_data.py` vs `../foundation @ 29c5840f94ac` | `56193cd2…` / `3bf64835…`. Both match. |
| Dry-run receipts | `5342a1aa…` / `b1e60b69…`. Both match line 232. |
| Mandatory audits | 19/19 `True` and `all_mandatory_audits_passed == True`. Scorecard `n_passed = 8 / 9`. |
| PII / local-path leaks | 0 hits for home-dir paths, usernames or emails in both the findings file and the receipt. |
| Numeric cross-check | Every number in these places matches the receipt: the 9 Holm rows, all 22 subtest rows (means, CIs, W/T/L, two-sided p), the 5×8 Family 1 arm table, the 9 fold-0 utterances, the Family 2 arm table, every cell of the 26×4 GoC table, the rulers (including C3′ center-renorm K̂), seeds, invariants and wall times. |
| Fold-level re-derivations | 17 of 20 folds beat ln 4, and all 3 controls are above ln 4 on 20/20 folds. exp(−1.2921) = 0.2747. Fisher exact for 5/20 vs 1/20 gives p = 0.1818. On `c5_t0_dr2_vs_empty`, W₊ = 98 vs E = 105. C5-T2 passes on 1/20 folds. |
| Cited code lines | `zero_nn/goc_battery_and_mouth.py:211–213` contains the `argmax`/`argpartition`/`argsort` calls. The `combine_iut` tie-break key `(p_eff, −mean_diff)` does select `c5_t0_dr2_gt_zero`. The "20 × 6 = 120" figure matches the bench docstring at line 1318. |

## Severity Table (Round 2)
| Severity | Count | Items |
|---|---|---|
| **P0** | **0** | — |
| **P1** | **1** | **R2-P1-1.** Lines 31 and 179 say H3a was "`20/0/0` vs. all 3 per-arm controls". The receipt gives `surprisal_50k_vs_empty` **19/0/1**, `surprisal_50k_vs_abelian` **19/0/1**, and `surprisal_50k_vs_random_haar` 20/0/0. The binding result is 19/0/1, which the document's own lines 59 and 81–82 report correctly. This is the same kind of W/T/L transcription error as R1's P0-1, in the Executive Summary and §6 Takeaway 1. It does not change the H3a PASS or p_holm = 7.629e-06. **Fix:** "`19/0/1` vs. `Before_Empty` and `Abelian_SO2`, `20/0/0` vs. `Random_Haar`". |
| **P2** | **1** | **R2-P2-1.** Line 180 says Random_Haar "matches or exceeds `Transplanted_NonAbelian` on **every** ungrounded trajectory/steering probe". The receipt contradicts this on five probes where Random_Haar is lower: C1′ H₁ (0.1072 vs 0.2495), C2 segments (4.2917 vs 5.0250), C2 pass rate (0.4583 vs 0.4667), C4 χ (0.0451 vs 0.0895), and C4 PAS (0.3869 vs 0.3913). **Fix:** limit the claim to the four probes the sentence names (C2 winding, C4 `pass_i`/adj, C3a angle, C5b \|z\|). |
| P3 (note) | 2 | (a) The R1 post-run audit is not archived under `audits/`, unlike the Fable pre-audit cited on line 5. The rows below were therefore reconstructed from the line-10 revision note, the explicit `P2-3` tag on line 210, and the matching disclosure text. Archive R1 and R2 verbatim. (b) Both result files are still untracked; commit them together so git history backs the "untouched" claim. |

## R1-to-R2 Closure Table
| R1 ID | Finding (reconstructed) | v1.0.1 Location | Receipt Evidence | R2 Status |
|---|---|---|---|---|
| **P0-1** | Wrong binding subtest in the H3c row | L33, L61, L86, L90 | binding `c5_t0_dr2_gt_zero`, −0.03449, CI [−0.0485, −0.0216], 2/0/18, p_raw = p_holm = 1.0 | **CLOSED** |
| **P1-1** | Zero-`argmax` claim scoped too broadly; Mouth decoding uses argmax | L18, L99 | AST audit covers C0 and d433 only; argmax is at `goc_battery_and_mouth.py:211–213` | **CLOSED** |
| **P1-2** | H1c asymmetry: supervised organ vs. zero-shot donor LLMs | L25, L99 | `raw_4_llm_em_overall` matches; disclosure present | **CLOSED** |
| **P1-3** | Effective chance is not 1/50,257 (rank-limited ridge Mouth; 1/K after C0) | L23–24, L98 | 1/13 = 7.7%, 1/6 = 16.7%; controls give the chance level | **CLOSED** |
| **P1-4** | C2/C4 effects come from any non-identity rotation; closure is trivial at R = I | L32–33, L179 | C2 winding 0.55 = 0.55, `pass_i` 1.0 = 1.0, Abelian 1.0917; Empty closure 1.0 | **CLOSED** |
| **P2-1** | Abelian commutator: within-sector vs. cross-sector | L19 | 5.689e-15 global; 5.128 in the Fam1 Abelian arm `max_commutator_fro` | **CLOSED** |
| **P2-2** | H3a ln 4 framing (geometric vs. arithmetic p; fold count) | L31 | 0.2747 / 0.3048; 17/20; controls 20/20 above ln 4 | **CLOSED** (W/T/L in the same sentence is R2-P1-1) |
| **P2-3** | SHA audit-scope footnote | L210 | 6 + 5 + 3 = 14; 11 `pinned_upstream_sha_checks` all True; disk hashes verified | **CLOSED** |
| **P2-4** | Two-part directional gate and IUT tie-break | L90 | W₊ = 98 < 105; key `(p_eff, −mean_diff)` confirmed | **CLOSED** |
| **P2-5** | C1′ Abelian vs. transplant contrast is not significant | L182 | 5/20 vs 1/20; Fisher p = 0.1818 | **CLOSED** |
| **P2-6** | G_hol algebraic zeros kept as a reference, not tested | L32 | `algebraic_identities_reference`: 0.0 / 5.622e-15 | **CLOSED** |
| **P2-7** | Per-fold `raw_llm_em_folds` missing from the receipt | L99 | Key absent from `family1_open_vocab_50k_mouth` | **CLOSED** |
| **P2-8** | Family 1 non-blind re-evaluation status | L22, L97 | `blindness_status = non_blind_reanalysis_…` | **CLOSED** |

**Closure: 13/13 R1 items closed · 0 regressions in corrected text · 0 PII leaks · receipt untouched.** Remaining before a full PASS: fix R2-P1-1 at lines 31 and 179; fixing R2-P2-1 at line 180 is recommended. Nothing was modified during this audit.

---

## Part II — Round-1 Post-Run Adversarial Audit (`Findings v1.0.0`, Verbatim)

# Post-Run Adversarial Audit — EXP-NEXT-17 (CONV-023, v2.1.0 Confirmatory Results & Findings)
**Auditor:** Claude Opus 5.5 · **Date:** 2026-12-01 · **Mode:** Read-Only Post-Run Adversarial Audit

## Overall Verdict: CONDITIONAL PASS

- **The run and its receipt pass.** I independently recomputed provenance, hashes, the seed ledger, the invariants and all 22 statistical tests (21 IUT subtests plus H1b). Nothing disagreed. The 8/9 scorecard, with H3c failing, is correct.
- **Findings v1.0.0 can't be frozen as written.** The master scorecard has one P0 transcription error, and there are four P1 candor or framing problems. None of them changes a hypothesis verdict. All are text-only fixes.

Nothing in the repo was modified. Plan mode blocked writing this report to the plan file, so it exists only in this message.

## Severity Table

| Severity | Count | Summary |
|---|---:|---|
| **P0** | 1 | The H3c scorecard row contradicts the receipt in 5 fields (binding subtest, sign of mean diff, CI, W/T/L) |
| **P1** | 4 | Missing effective-chance and supervised-readout disclosure; a false "optimal constant prior" claim; Before_Empty-only effects credited to the transplant; "Frontier LLM" framing of H1c |
| **P2** | 8 | No direction column; pre-audit status wording; SHA-audit naming; argmax scope; C1′ significance; LLM fold arrays not saved; Abelian commutator scope; reading too much into the null |

## Independent Verification Checklist

| # | Check | Method | Result |
|---|---|---|---|
| 1 | `git_head_platonic_manifolds` `0417465bfb80…` | `git cat-file`, `rev-parse HEAD` | ✅ The commit exists and is HEAD. Only the 2 result files are untracked. |
| 2 | `git_dirty_pre/post == False` | Receipt plus code path (`--porcelain` counts untracked files; confirmatory mode aborts before running on a dirty tree) | ✅ |
| 3 | 14 `sha256_locks` against disk | Recomputed SHA-256 | ✅ 14/14 |
| 4 | 14 locks against commit `0417465` | `git show <commit>:path` | ✅ All 5 tracked platonic-manifolds files match, and `d433_body.py`/`d433_data.py` match at foundation `29c5840f94ac`. ⚠️ The other 7 locks (atlas, tokenizer, problems file, 4 traces) are git-ignored, so I could only check them on disk (P2-3). |
| 5 | Upstream pins against the tracked `results/exp_next_16_stage_s3_living_mind_results.json` | Compared key by key | ✅ The transplant module, `d433_body`, `problems_json` and the 4 traces match. ⚠️ `d433_data`, `cc_atlas` and `gpt2_tokenizer` don't appear in the EXP-16 JSON at all (P2-3). |
| 6 | `git diff --stat 9d57bf2 -- zero_nn/` | git | ✅ The 16 earlier modules are unchanged. `__init__.py` changes are additive only (version 0.11.0→0.12.0 plus re-exports), and `goc_battery_and_mouth.py` is new. |
| 7 | `zero_writes_to_foundation`, d433 hashes | Disk SHA, foundation HEAD, `git status` | ✅ `56193cd21d89214a` and `3bf648353c5540cc` match. Foundation has 3 untracked entries, all outside `lm_core/` (Fable R3 noted the same). `d433_body.py` imports only `d433_data`. |
| 8 | Seed ledger | Re-derived `derive_seed` and the full seed list from scratch | ✅ 7,174/7,174 confirmatory and 1,462/1,462 dry-run seeds unique, 0 overlap, min 234,621, max 1,999,513,396, none below 100,000 |
| 9 | All 22 tests | My own exact Wilcoxon (a different algorithm from the bench's), my own average ranking, and the bootstrap replayed with the derived seeds | ✅ Means, mean diffs, CIs, W/T/L, `p_raw` and direction flags all match to ≤1e-9 |
| 10 | H1c LLM per-fold exact match | Rebuilt from the EXP-16 cache traces (the receipt doesn't store them) | ✅ All 4×20 folds reproduce `raw_4_llm_em_overall` and every H1c subtest |
| 11 | IUT max(p), binding subtest, Holm-3 | Re-implemented | ✅ All 9 bindings, `p_raw`, `p_holm` and `passed` flags match; 8/9 |
| 12 | Fold arrays against summary means | Families 1, 2 and 3 | ✅ All match; `f1_min` is 1.0 on 20/20 folds |
| 13 | Findings numbers against the receipt | Parsed 385 table cells and inline values | ❌ 5 mismatches, all in line 60 (the H3c row). Everything else matches, including every SHA prefix, ruler value, GoC table cell, sample utterance and audit row. |
| 14 | 19 mandatory audits | Receipt plus code | ✅ All 19 true (P2-3 explains what the SHA audit actually checks) |
| 15 | Fable R3 signed-off hashes against the hashes that ran | Audit line 29 against the receipt | ✅ Identical: prereg `3eb40a0a`, bench `f37772c7`, module `079f75fb` |
| 16 | Local path / PII leaks | Searched the receipt and Findings for home-directory paths, usernames and email addresses | ✅ 0 hits |

## P0 Findings

**P0-1 — The H3c row of the master scorecard contradicts the receipt.**
- **Where:** `results/FINDINGS_EXP_NEXT_17_MOUTH_AND_GOC_2026-12-01.md:60`
- **Findings says:** `` `+0.0057` (`[-0.0195, +0.0331]`) | `9/0/11` (binding: `c5_t0_dr2_vs_empty`) ``
- **The receipt says:** binding subtest `c5_t0_dr2_gt_zero`, mean diff −0.03449, CI [−0.04849, −0.02156], W/T/L 2/0/18.
- **Why the receipt is right:** Both subtests have an effective p of 1.0. `combine_iut` breaks that tie on the mean difference (`experiments/exp_next_15_multimodel_harvesting/bench_exp_next_15_multimodel_harvesting.py:356`), which picks `gt_zero`. My re-implementation picks the same one.
- **Why it matters:** The headline table shows a small, non-significant positive effect. The real binding test is strongly negative: dR2 is below zero on 18 of 20 folds. That softens the pre-registered honest null. The FAIL verdict itself is unaffected.
- **Fix:** Change the row to `` `-0.0345` (`[-0.0485, -0.0216]`) | `2/0/18` (binding: `c5_t0_dr2_gt_zero`) ``.

## P1 Findings

**P1-1 — Two disclosures the prereg requires are missing (prereg §1.2–1.3, R2-P2-4).**
- **Where:** lines 22 and 24 ("zero candidate list!") and lines 93, 123 and 141.
- **What's missing:** The Findings never uses the words "supervised", "rank", "chance" or "1/K".
  - Each ridge Mouth (`zero_nn/goc_battery_and_mouth.py:87–111`) can only output vectors in the span of the train answer embeddings: rank ≤3, 13, 4 or 2 depending on the slot. So the "open vocabulary" choice over 50,257 tokens is in practice limited to a few train-answer directions.
  - The cleaned arms snap to K = 6, 13 or 8 prototypes, so their chance level is 1/K, about 7.7–16.7%.
  - The Mouth is supervised regression on train ground-truth answers.
- **Fix:** Restate prereg §1.2–1.3 in §4. Change "zero candidate list" to "no explicit candidate list; chance level is set per arm by the rank-limited readout, not 1/50,257."

**P1-2 — H3a calls a control "optimal" when it provably isn't, and omits the ln 4 reference.**
- **Where:** line 30, which describes Before_Empty as an "optimal constant 4-direction prior `true_p = 0.1449`".
- **Why it's wrong:** The best constant guess over 4 directions can't score worse than ln 4 = 1.3863 nats. Before_Empty scores 1.9723, so it isn't optimal.
- **Missing context:**
  - The transplanted arm (1.2921 nats, geometric-mean p 0.2747) beats a plain uniform 4-way guess (p 0.25) by only 0.094 nats, on 17/20 folds.
  - Every control is worse than uniform on 20/20 folds, because the β=12 softmax leaks probability into the rest of the 50K vocabulary.
- **Fix:** Delete "optimal constant 4-direction prior" and add the ln 4 reference and the 0.094-nat margin.

**P1-3 — Effects that only show up against the frozen Before_Empty arm are credited to the transplant.**
- **Where:** lines 31, 32 and 173.
- **C2 and C4 (line 32):** The text says the transplant "activates … winding (C2: 0 → 0.55) … poised dynamics (C4: 0 → 1.00)". Random_Haar matches exactly (C2 0.5500, C4 `pass_i` 1.0000), and Abelian exceeds it (C2 1.0917, `pass_i` 1.0). These are effects of any non-identity rotation compared with R = I, which is the kind of comparison R1-P0-3 removed from the hypotheses.
- **Closure (line 173):** It says the transplant "turns on … identity-loop closure 0.9588". But Before_Empty scores 1.0000 on all 20 folds, trivially, because R = I closes every loop.
- **Mislabeled value (line 31):** "`Before_Empty = 0.0000`" sits next to the closure numbers but is actually the G_hol value.
- **Fix:** Credit C2 and C4 to "any non-identity rotation (matched by Random_Haar and Abelian)". Say closure is trivially 1.0 for R = I, so H3b only distinguishes the transplant from Random_Haar. Relabel line 31's values as G_hol.

**P1-4 — H1c framing (line 24).**
- **"Frontier" is wrong:** "Sweeping All 4 Raw Frontier LLMs" describes open-weight models of 0.6B–4B parameters.
- **The comparison is lopsided, and the Findings doesn't say so:**
  - The organ side gets a readout fitted to train answers, C0 snapping to 1/K prototypes, and operators harvested from these same LLMs' train traces.
  - The LLMs get zero-shot free generation, with parse failures counted as wrong.
- **Fix:** Say "4 small open-weight donor LLMs (0.6B–4B)" and add one sentence on the asymmetry.

## P2 Findings

1. **The subtest table has no direction column (lines 85–87).**
   - Line 85 shows p = 1.907e-05 for a test whose effect runs in the wrong direction, so it reads as significant.
   - Line 86 has mean diff +0.0057, yet the code marks it unfavorable. The code also requires the rank sum W+ to exceed its expectation (`bench_exp_next_15…py:348`; here 98 < 105). That rule is stricter than the prereg text at line 70, which only requires mean diff > 0. It doesn't change any verdict.
   - Fix: add direction and effective-p columns, and a footnote on the two-part rule.
2. **Pre-audit wording (line 5).** "PASS 0/0/0 across R1→R2→R3" suggests every round passed. Actually R1 was FAIL (3/9/9), R2 was CONDITIONAL (0/1/8), and R3 passed with 7 non-blocking P3 notes.
3. **The SHA audit checks less than its name says.**
   - For the 14 locks, the audit at bench line 1860 only checks that each hash string is non-empty, so it can't fail. Fable R1 flagged the same pattern earlier.
   - At line 1782 the 5 cache pins are set to True only after an earlier check that would have stopped the run. That's legitimate, but nothing in the receipt shows it.
   - Three of the 11 pins aren't in the EXP-16 JSON, contrary to prereg §4 item 4.
   - Seven of the 14 locked files are git-ignored.
   - I verified all of these independently. Fix: a footnote in §7.
4. **The zero-argmax claim has a limited scope (lines 17 and 107).** It covers the C0 clean-up and `d433_body.py` only. The 50K Mouth itself picks words with `np.argmax`/`argpartition`/`argsort` (`goc_battery_and_mouth.py:211–213`).
5. **The C1′ contrast isn't significant (line 176).**
   - 1/20 vs 5/20 folds gives Fisher exact p = 0.18, and C1′ was pre-registered as a neutral diagnostic.
   - The "0D point set vs continuous loop" explanation is after the fact.
   - "Abelian_SO2" is actually a fitted multi-plane rotation torus (`fit_abelian_torus_u1`), not a single planar SO(2).
   - Fix: label it descriptive only.
6. **The receipt doesn't store the per-fold LLM results (`raw_llm_em_folds`).** So H1c can't be recomputed from the receipt alone. I reproduced it exactly from the git-ignored EXP-16 cache.
7. **The Abelian commutator figure is within-sector only (line 18).** The `5.689e-15` value holds inside each sector. The Family 1 Abelian arm's cross-sector maximum is 5.128 and isn't mentioned. That's harmless because no problem mixes sectors, but line 18 should say "within-sector".
8. **Reading too much into the null (lines 32 and 175).** Phrases like "without *yet* … reflexive C5 self-modeling" and "error-monitoring manifold" claim more than the result shows. Suggested wording: "no unique self-variance beyond OTHER + AR."

## Reported Honestly (no defect)

- Family 1 is labeled non-blind (lines 21 and 93), and each arm fits its own train-only Mouth.
- The C3′ ruler is withheld as failed (plane K̂ 1.421 > sphere 1.020).
- The H3c null is reported correctly in the narrative and subtest table: dR2 −0.0345, 0/20 folds pass, and the baseline R² (0.8322) beats the full model (0.7977).
- C5-T2 passes on 1/20 folds.
- Takeaway 2 discloses that Random_Haar matches the transplant on C2, C3a, C4 and C5b.
- The step counts check out: 302,751 filler and 4,449 gauge steps, 1,160 ODE races, 400/400 single-lit recall.
- The deep-story count is 200, as stated.

## Required to Lift to PASS

Issue Findings v1.0.1 fixing P0-1 and P1-1 through P1-4. All are text edits; the P2s are recommended. No re-run is needed, and the receipt shouldn't be touched.
