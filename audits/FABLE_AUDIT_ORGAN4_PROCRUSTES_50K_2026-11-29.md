Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 3 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Adversarial Audit: Organ 4 Procrustes Gauge Transport × 50K Coherence Capital Atlas

**Date:** 2026-11-29 · **Mode:** read-only; no repository file was modified.

## Verdict: CONDITIONAL PASS

| Severity | Count |
|---|---:|
| **P0** (critical / blocking) | **0** |
| **P1** (major / must-fix) | **7** |
| **P2** (minor / advisory) | **15** |

Every number I re-derived reproduces, and I found no test leakage and no arithmetic or statistical bug. The seven P1s are about what the numbers are claimed to show: two Pillar 1 contrasts cannot fail by construction, the "non-abelian" claim in Pillar 2 is untested, one "non-tautological" check is tautological, and several statements have no receipt.

## 1. Independent verification

Each row below was run in this session from the repo's `.venv`, with bytecode and cache writes disabled.

| Check | Result |
|---|---|
| `pytest` in platonic-manifolds | 40/40 pass |
| Seven provenance sha256 values in the results JSON | All match the files on disk |
| Procrustes test NLL, separate pipeline (own bank, query builder, scorer) | 6.423729 / PPL 616.30, exact match |
| Static atlas and Ridge raw test NLL | 6.674241 and 6.561850, exact match |
| Count-model bigram and trigram test NLL, separate implementation | 5.225434 and 4.680812, exact match |
| Count-model probability normalization | ≤ 2.2e-16 on 22 contexts (frequent, random, rare) |
| Val-subset Procrustes NLL at α = 0.4 | 6.4155 / 611.26, matches the calibration receipt |
| Holm-8 and exact Wilcoxon | Recomputed; agree (scipy cross-check on the tie-free case) |
| Fresh Pillar 3 holdout vs earlier slices | 0 sentence overlap with val, dev-test (blocks 1..227) and v1.2.0 (1001..1202); min block 1389 |
| Chunk sizes 13,248–15,727 and 277,498 transitions | Reproduced (not in the JSON; see P2-14) |
| `coherence_capital.py`, `sparse_coherence_capital.py` | No diff vs HEAD (`98d8467`) |
| `<local-home>/` strings in platonic-manifolds | None |

Two things I did not verify:
- **Atlas pool is train-only.** Its token counts match neither the first nor the last 49.152M train tokens, and no builder script exists. I relied on the earlier audit's confirmation.
- **Single-shot test access.** There is no run log. File timestamps are consistent with one benchmark run after the final calibration, but that is weak evidence.

## 2. P1 findings

### P1-1. Two of the four Pillar 1 contrasts cannot fail
- **Where:** `organ4_pillar1_r_super_npd.py:674-698`, `:772-773`; Findings lines 46, 50, 97-98.
- **What:** The span-deletion and flat arms are handed an empty inner-state list, so every inner clause is decoded from the single outer vector. At depth 2–3 the clauses have different answers, so joint-all is zero by construction.
- **Evidence:** All three baselines score 0.0 with std 0.0 in all 40 seed×depth cells (0 of 4,000 examples per arm). The reported delta equals the hero arm's own score (73.98 pp) in both contrasts.
- **Capacity mismatch:** The flat arm has one operator bank and one 48-D vector. The hero arm has three separately fitted banks and 1 + depth readout vectors (`:503-574`).
- **Fix:** Drop or relabel these two contrasts. Add a span-deletion arm that keeps `z_super`, so the contrast isolates applying `R_super`. Give the flat arm per-clause readout states, or compare it on outer role and polarity only.

### P1-2. The Pillar 1 abelian arm confounds commutativity with two other restrictions
- **Where:** `organ4_pillar1_r_super_npd.py:493-500`, `:541`; `procrustes_gauge.py:90-115`; Findings lines 50, 90.
- **What:** The fitted negation operator is a single-axis reflection (distance from identity 2.015, det −1). SO(2) blocks cannot represent that at all, so the abelian arm's 50.15% polarity is a determinant restriction, not a commutativity result.
- **Consequence:** Negation parity is itself an abelian computation (commuting reflections). The hero arm's 99.58% polarity does not use non-commutativity.
- **Basis:** Labelled "optimal", but it comes from a fixed heuristic (`R_cyc`) and is never optimized.
- **Fix:** Use a commuting family that allows ±1 eigenvalues with a jointly fitted basis. Remove "optimal". State that polarity is abelian.

### P1-3. Pillar 2 does not test a non-abelian advantage
- **Where:** `bench_organ4_procrustes_50k.py:282-300`; val receipt `sweeps.alpha_rho`; Findings title and line 59.
- **What:** Validation locked ρ = 0, so each prediction applies exactly one operator to the previous token. No operator products occur, so commutators cannot matter.
- **Evidence:** Recurrent transport lost on val (best ρ = 0.25 cell 611.71 and ρ = 0.45 cell 628.81, vs 611.26 at ρ = 0).
- **Capacity:** The abelian arm has 64 free parameters per operator in one fixed basis; O(128) has 8,128.
- **What the data support:** A per-word orthogonal lag-2 map beats a 64-parameter commuting family, the identity control, a permuted null and Ridge.
- **Fix:** Reword line 59 and the title. To claim a non-abelian advantage, evaluate at ρ > 0 against a capacity-matched non-commuting control, and disclose that ρ > 0 lost on val.

### P1-4. The "independent non-tautological energy verification" cannot fail
- **Where:** `procrustes_gauge.py:485-499`; Findings lines 54, 134; both JSONs.
- **What:** A step is accepted only if energy does not increase, so the final energy is at most the initial energy for every row regardless of correctness.
- **Evidence:** I ran it with an indefinite matrix, a non-symmetric matrix (where the gradient formula is wrong), and η = 1e6 where 0% of rows move. All returned 0 violations.
- **Fix:** Delete "non-tautological" and "certified". Report fraction of rows moved, backtrack failures, mean drop and gradient norm before and after.

### P1-5. The 2×2 match score is not an accuracy with a 50% null
- **Where:** `bench_organ4_procrustes_50k.py:668-675`, `:1146-1156`; Findings lines 66, 71, 177, 211.
- **Evidence from the receipts:**
  - Permuted null, forward-vs-reversed, GPT-2 L12: 40.75% (163/400, p = 2.5e-4 below chance).
  - Identity recurrence, Qwen: 20% on the transitive stratum (p = 0.004 below chance) and 96% on SRC/ORC.
- **Interpretation:** Significant below-chance scores and stratum swings suggest the score is dominated by alignment of one shared shift direction, so pairs are not independent trials. I did not run the decomposition that would confirm this.
- **Unsupported claim:** Line 177 says the Qwen result is "proving that the order signal comes from lexically bound non-abelian operators rather than generic recurrence". No test was run on the order metric, and on GPT-2 L12 the generic recurrence beats Procrustes 88.5% to 72.0%.
- **SRC/ORC:** Procrustes' 80% is matched by the abelian arm (80% / 76%) and Ridge raw (80% / 60%).
- **Fix:** Remove "proving". Add paired tests on the order metric. Score after removing the leave-one-out mean difference vector in both spaces. Counterbalance which sentence is "a".

### P1-6. Claims with no receipt
- **Ridge variants** (Findings lines 60, 114, 123): "16 count-scaled & zero-prior Ridge variants strictly on val" and "strongest val-tuned" appear in no script or receipt.
  - The benchmark hard-codes λ_rel = 5.0 (`:148`, `:157`) and β = 9.0 via `setdefault` (`:789`), then writes it as `beta_val_locked` (`:806`).
  - No zero-prior Ridge arm exists anywhere in the audited code.
  - My val sweep agrees in substance: λ_rel = 5 is the best Ridge (688.6 PPL), zero-prior is 709–724. Its val-optimal β is 8.0, not 9.0.
- **Preregistration** (Findings lines 42, 94): "four preregistered pillars" and "Pre-Specified Contrast". The only preregistration file in the repo is `PREREGISTRATION_E7.md`, which is a different study.
- **Fix:** Put the sweep and the β calibration in the calibration script and receipt. Remove "preregistered" or produce a dated document.

### P1-7. Article counts are wrong and one article is split across chunks
- **Where:** `bench_organ4_procrustes_50k.py:204`; Findings lines 53, 63-64, 115, 158; JSON `n_articles_test`, `n_distinct_articles`.
- **What:** The title regex matches two equation lines inside "Constant k filter" ("= 1 rad / s and a nominal impedance k =", "= 1 henry and capacitance C =").
- **Consequences:**
  - The test split has 60 articles, not 62.
  - That article's three fragments land in chunks 4, 10 and 12, so "strictly article-disjoint" is false for it.
  - Pillar 3's "34 distinct complete Wikipedia articles" is 33 real articles plus one fragment.
- **Impact:** 324 tokens, 0.12% of transitions. The statistics do not change; the counts and the word "strictly" do.
- **Fix:** Tighten the regex or carry titles from the raw file, re-run, correct the prose.

## 3. P2 findings

| # | Finding | Where | Fix |
|---|---|---|---|
| P2-1 | α and ρ swept only for Procrustes, then imposed on every comparator. In my val sweep the identity control prefers α = 0.3 (755.3 vs 771.8); Ridge and abelian prefer 0.4. Conclusions hold. | `calibrate…py:515-530`, `:557-565` | Per-arm α in calibration |
| P2-2 | Grid-edge selections: γ = 4.0 (top edge, still improving), λ_ridge = 0.5 (bottom edge), β = 9.5 edge in the λ sweeps | `calibrate…py:475-554` | Extend grids |
| P2-3 | "KN-Trigram" backs off to a raw-count bigram, not continuation counts; D fixed at 0.75; in-script normalization is one context per model | `bench…py:431-435`, `:478-496` | Relabel or implement true KN; record a multi-context check |
| P2-4 | `mps_vs_cpu64_max_nll_diff` is a difference of means over the first 2,048 of 277,498 transitions, one arm | `bench…py:834-842` | Rename; widen |
| P2-5 | Gauss-Seidel violation counter is dead code (inner condition unreachable), so "0 violations" is vacuous. The Thm 5a check is matrix associativity on ≤20 depth-1 calibration sentences, not the evaluated arm, and records no count of checks. | `pillar1…py:200-202`, `:576-595`; Findings 51, 102, 105 | Fix counter; record check count; scope the claim |
| P2-6 | Line 103 says 1.891e-14 covers "R_ops and composed R_super"; composed max is 3.944e-14. Line 50 implies a joint-all contrast for the abelian arm; none was run. | Findings 50, 103 | Correct |
| P2-7 | Applying `R_super` lowers outer-role accuracy in 18 of 20 seeds (−2.61 pp, exact one-sided p = 5.7e-6). Line 50 calls this "small finite-sample drift". | Findings 50; `pillar1…py:540` | Report as a contrast; revisit the λ = 25 prior |
| P2-8 | Undisclosed Pillar 1 scope: token vectors are the generator's own embeddings and the decode codebook; cluster count 7 equals the true class count; depth-labelled corpora find the openers; every clause is exactly 4 tokens | `pillar1…py:353-355`, `:464`, `:473` | Disclose |
| P2-9 | The library's span-composition path is not what Pillar 1 runs: one-token virtual spans with an override, and `z_super` comes from a separate bank outside the library. Docstring says "innermost-to-outermost" but nested spans are rejected. | `pillar1…py:608-646`; `procrustes_gauge.py:527`, `:555` | Clarify |
| P2-10 | Pillar 3 contrasts use only Top-10, at ceiling for two of three targets (12 of 18 contrasts are 0 with p = 1). Top-1 vectors are computed and unused; Procrustes is last on GPT-2 L6 (96.75%) and second-to-last on Qwen (93.50%). Ridge raw is excluded from the contrast families. Bootstrap ignores article clustering. | `bench…py:1129-1131`, `:1247-1265` | Add Top-1/MRR and cluster bootstrap |
| P2-11 | "Realistic separation closely tracking GPT-2" (0.0379 vs 0.0458): the permuted null is closer (0.0489) | Findings 70, 211 | Drop or include the null |
| P2-12 | "Statistically Powered" with n = 25 per stratum and no power analysis; pair order not counterbalanced; "zero overlap with WikiText-103" asserted, not checked | `organ4_compositional_probes.py:9`; Findings 68 | Soften; add check |
| P2-13 | Labels: "50,257-Word" is GPT-2 subword tokens; JSON key says 35 articles; docstring says blocks ≥ 1389 but code is ≥ 1203; "Holm-7" comment for 8 contrasts; dead `_loo_order_2x2` while the docstring advertises it; "derangement" comment on a plain permutation | `bench…py:18-21`, `:905`, `:972`, `:1134-1143`; `procrustes_gauge.py:312-321` | Rename; delete dead code |
| P2-14 | `test_accessed`, `llm_accessed`, `strict_val_only` are hard-coded literals, and the script deserializes the test split before deleting it. Chunk sizes are not in the JSON. No run log. Three experiment scripts hard-code `<local-home>/…` paths. `procrustes_gauge.py` and its tests are untracked, so the sha256 ties to no commit. | `calibrate…py:31`, `:389-392`, `:604-606`; `bench…py:58-64`; `pillar1…py:31` | Load only needed splits; log runs; commit |
| P2-15 | Ridge mechanism (line 150) is untested. "Proving 90% of the gain" (line 57) uses a control at the hero's α. Line 61 frames trigram counts as the ceiling, but the bigram also wins 3.3× (185.94 vs 616.30). | Findings 57, 61, 150 | State as hypothesis; soften |

## 4. Direct answers to the audit questions

**Pillar 1**
- **Is `R_super` genuinely applied?** Yes, through the library, and the ablation changes polarity from 99.58% to 50.20%. It is a product of clause-level locked operators, one matrix multiply, not a product of word operators over the span.
- **Non-identity modifier:** The 2.015 distance is a fitted outcome matching the designed 1-D reflection, so not tautological, but designed in.
- **`z_super` retention:** Tautological as a contrast (P1-1).
- **Label or parse-tree leakage:** No parse trees. Depth labels, role-supervised targets, oracle embeddings and an oracle cluster count are used (P2-8).
- **Cluster purity:** Diagnostic only, never fed to the model. Mean 0.99898, min 0.97959.
- **Baselines handicapped?** Yes, all three (P1-1, P1-2).
- **Thm 5a verified independently?** Independent in implementation, trivial mathematically, and not on the evaluated arm (P2-5).

**Pillar 2**
- **Article-disjoint chunks:** 59 of 60 articles (P1-7).
- **Val calibration test-free:** Yes by code reading and by replication. The flags are self-attested (P2-14).
- **Ridge comparators fair:** Procedure is asymmetric, but the gap survives my per-arm tuning (best Ridge 688.6 vs 611.3 on the val subset). The count-scaled arm is unreceipted and the zero-prior arm does not exist (P1-6).
- **Count-model normalization and parity:** Verified independently; the in-script checks are thin (P2-3, P2-4).
- **Relaxation energy check:** Tautological (P1-4).
- **Wilcoxon and Holm:** No bugs. Ties are handled exactly; Holm is standard step-down.

**Pillar 3**
- **Fresh slice disjoint:** Yes, verified by recomputation.
- **`alpha_sent` unsupervised:** Yes; it is the LM-val α = 0.40 with no LLM involvement.
- **Pooling and `padding_side`:** Intact (right padding, masked mean of unit-normalized states).
- **Val-centered 2×2:** Leak-free (both means from val) and tie-safe (`cc_mean` is exactly 0.5). Interpretation is the problem (P1-5).

**Pillar 4**
- **Minimal pairs:** Clean on reading; all 100 role-swaps keep the token multiset; 25 per stratum. Not counterbalanced.
- **Claims:** Mostly candid: negation ceiling flagged, polarity null reported, Ridge tie reported. Overclaims are P1-5, P2-11, P2-12.

**Prose vs JSON**
- I checked every key number in the Findings against both JSONs (tables, contrasts, invariants, calibration values). All match to the stated rounding.
- Exceptions: 62 and 34 article counts (P1-7), the "β* (val)" label on the count-scaled arm (P1-6), the 1.891e-14 scope and the abelian joint-all contrast (P2-6), and chunk sizes absent from the JSON (P2-14).

**Repo hygiene**
- Both protected files are untouched and there are zero path leaks in platonic-manifolds.
- The working tree there has two modified files (`pyproject.toml`, `zero_nn/__init__.py`: version bump and exports) and two untracked files (the new module and its tests).

## 5. Conditions to close

1. Fix the title regex, re-run, and correct 62→60 and 34→33 (P1-7).
2. Move the Ridge-variant sweep, per-arm α and every test β into the calibration script and receipt; remove "preregistered" or supply the document (P1-6, P2-1).
3. Replace the two by-construction Pillar 1 contrasts with fair arms, and fix the abelian comparator (P1-1, P1-2).
4. Reword Pillar 2 as a per-word orthogonal lag-2 map result, or test composition at ρ > 0 with a capacity-matched control (P1-3).
5. Remove "non-tautological" and "certified" from the relaxation claim and report informative diagnostics (P1-4).
6. Remove "proving" from the order-sensitivity claim; add tests and a shift-removed score (P1-5).

The plan file at `<HOME>/.claude/plans/perform-an-independent-ruthles-transient-galaxy-of-eff1e4d1-b0df-4f63-8947-7cbc6f6ae79b.md` holds a compact copy of this verdict and remediation order. The session is in plan mode and the plan-approval tool is not available here, so I am ending with the report itself.
