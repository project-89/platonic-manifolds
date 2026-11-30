Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 3 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Round-2 Adversarial Audit: Organ 4 Procrustes Gauge Transport × 50K Coherence Capital Atlas (v2.0.0)

**Date:** 2026-11-29 · **Mode:** read-only; no repository file was modified.

## Verdict: CONDITIONAL PASS

| Severity | Count |
|---|---:|
| **P0** (critical / blocking) | **0** |
| **P1** (major / must-fix) | **1** |
| **P2** (minor / advisory) | **12** |

Every v2.0.0 number I re-derived reproduces exactly, and I found no leakage or arithmetic bug. Six of the seven Round-1 P1s are closed. The seventh (P1-2) is only partly closed: the headline still attributes the abelian arm's inner-role collapse to non-commutativity, and I built a commuting family that solves that task at 93%.

## 1. Independent verification

All checks ran in this session from the repo `.venv` with cache and bytecode writes disabled.

| Check | Result |
|---|---|
| Seven provenance sha256 digests | 7/7 match the files on disk |
| `pytest` in platonic-manifolds | 41/41 pass (8 in `test_procrustes_gauge.py`) |
| Test articles | 62 loose title candidates minus the 2 equation lines = **60**; val = 60 |
| Article-disjoint partition | Rebuilt independently: chunk sizes and article counts equal the JSON; every block in exactly one chunk; **0 split articles**; "Constant k filter" is one article (blocks 1389–1437) |
| Fresh holdout | **33** articles with `min_block ≥ 1203` (first starts at 1389); 400 sentences across 33 articles; 0 overlap with val or with test blocks < 1203 |
| Pillar 2 NLL, separate CPU float64 pipeline | Procrustes 6.420664 / 614.41, count-scaled Ridge 6.538173 / 691.02, identity 6.626978 / 755.20: exact; per-chunk diff ≤ 5.9e-07 |
| Wilcoxon and Holm-10 | Recomputed with scipy from per-chunk NLLs: 20/0 on all ten, p = 1.907e-06, Holm 1.907e-05 |
| Count models | 5.225434 and 4.680812, identical to the values I recomputed in Round 1 |
| Pillars 3 and 4 | Fresh GPT-2 and Qwen extraction, my own shift-removed scorer: 0 mismatches across 8 composers |
| Cluster bootstrap | Reproduced; a 200k-draw sign-flip gives smaller p than the reported floor values |
| Pillar 1 | Seeds 42611 and 42630 re-run: identical to the JSON per-seed records |
| Operator-statistics caches | All 2,000 slot counts in each of the three caches equal train-only trigram counts; `M`/`G` spot-checks match to float32 accumulation error |
| Calibration receipt | Locked hyperparameters identical in both JSONs; every sweep number quoted in the Findings matches |
| Run order | Calibration ended 21:50:57; benchmark ran 21:51–22:03; one benchmark run after the final calibration |
| Protected files, path leaks | `coherence_capital.py` and `sparse_coherence_capital.py` have no diff vs HEAD; no `<local-home>/` strings |

Not verified:
- **Atlas pool is train-only.** No builder script exists. Token counts are consistent with windows sampled with replacement from train, and the pool has zero counts for the 8 tokens that occur only in val/test. That is circumstantial.
- **The "2,551 zero-`sorry` nodes" count.** The Lean file and commit `0ac350751` exist and the file contains no `sorry` tactic; I did not build it.
- I did not run the repo's `agent_context_sync.sh` / `agent_registry_check.sh`, to keep the session strictly read-only.

## 2. Disposition of Round-1 P1 findings

| R1 | Finding | Disposition | Evidence | Residual |
|---|---|---|---|---|
| **P1-1** | Two Pillar 1 contrasts could not fail | **CLOSED** | New `npd_span_deletion_with_z_super` arm keeps identical `z_super` and omits only `R_super` (+49.38 pp polarity, +34.55 pp joint-all, 20/0/0). Flat arm compared on `outer_joint` only. | R2-P2-2 |
| **P1-2** | Abelian arm confounds commutativity with other restrictions | **PARTIALLY CLOSED** | Determinant confound fixed: det = −1 in 20/20 seeds, polarity 99.20%, and the Findings now say parity is abelian. Basis is still a fixed heuristic. | **R2-P1-1** |
| **P1-3** | Pillar 2 does not test a non-abelian advantage | **CLOSED** | Scope note says ρ = 0 applies one operator per prediction and is "not a non-abelian commutator effect"; ρ > 0 losses on val are in the receipt (607.45 vs 608.63 vs 626.73); 8,128 vs 64 DOF disclosed; title reworded. | None |
| **P1-4** | "Non-tautological" energy check cannot fail | **CLOSED** | Claim removed from Findings and JSON. Reported instead: rows moved, gradient norm 0.2282 → 0.0016, rejections, energy drop. I confirmed the single unmoved row is a zero vector. | R2-P2-11 |
| **P1-5** | 2×2 score is not an accuracy with a 50% null | **CLOSED for Pillar 3** | "Proving" removed; article-clustered tests on the order metric; leave-one-out shift-removed score implemented correctly; Procrustes-ties-identity is stated. | R2-P2-1, R2-P2-5 |
| **P1-6** | Claims with no receipt | **CLOSED** | 16-variant Ridge sweep is in the script and receipt; every per-arm α and β is read from the receipt; no hard-coded β; "preregistered" removed. | R2-P2-4, R2-P2-8 |
| **P1-7** | Article counts wrong, one article split | **CLOSED** | 60 articles, 0 split, 33 fresh: all reproduced independently. | None |

## 3. Open P1

### R2-P1-1. The inner-role collapse of the abelian arm is not a commutativity result
- **Where:** Findings lines 48–49, 76, 96–97; `organ4_pillar1_r_super_npd.py:19`, `:164-165`, `:533-592`; `bench_organ4_procrustes_50k.py:8`.
- **Claim:** "Non-commutativity vs Abelian parity cleanly separated"; the abelian arm collapses to 11.45% "on non-commutative SRC-vs-ORC inner role binding" (+88.44 pp).
- **Counter-evidence:** I constructed an exactly commuting orthogonal family for the same inner task: SO(2)^24 in one shared basis, four class operators, max pairwise commutator 1.9e-13. On the same 20 generator seeds, with unseen nouns 20..31 and decode over all 32 nouns, it scores **93.43% mean inner-role accuracy (min 86.36%)**.
- **How it works:** Commuting operators do transport the head noun identically in SRC and ORC, but argmax decoding still succeeds by splitting the head across both role slots at lower amplitude than the embedded noun.
- **Limits of my test:** I found the family with generator knowledge and gradient search. It shows such a family exists; it does not show a label-free closed-form fit would find it.
- **The comparator's basis is not fitted:** `Q_ab` comes from a fixed Schur/eigenvector heuristic and is never optimized. The docstring at `:164` says the fitter "jointly refines the shared orthogonal basis Q_ab when beneficial"; no such code exists. Lines `:19` and `:533` and the bench header say "jointly fitted".
- **Supporting signal in the receipts:** The abelian arm also fails main-clause outer role (24.04% vs 88.50% for span deletion), which is not an SRC/ORC task. Its weakness is general.
- **Consequence:** Two of the six "fair" contrasts (abelian inner role, abelian joint-all) are against a comparator far below what a commuting family can reach.
- **Fix:** Either reword to "a closed-form-fitted commuting family in a heuristic basis fails; an optimized commuting basis reaches about 93% on inner roles", or re-run the arm with an optimized basis and report that gap. Correct the three docstrings.

## 4. P2 findings

| # | Finding | Where | Fix |
|---|---|---|---|
| R2-P2-1 | Pillar 4 "shift-removed" role-swap score removes no shift. Counterbalancing flips half the pair differences, so the leave-one-out mean is near zero. In a shared-shift-only simulation the as-run score is 74.8% against 50.2% in canonical orientation. On the real data, orientation-correct per-stratum removal moves SRC/ORC values a lot (see table below). The sentence "Counterbalancing moved `cc_identity_recurrent` on G12 to 51.0%" cannot be true for the raw score, which is exactly invariant to the swap. The null verdict stands. | `bench…py:1059-1066`, `:729-750`; Findings 64, 195–210 | Remove shift in canonical orientation per stratum, or drop the SR columns; delete the sentence |
| R2-P2-2 | "ALL 6 FAIR CONTRASTS PASS" counts a significant deficit (outer role −2.61 pp, 2/0/18) as a pass. The abelian joint-all baseline is 0 of 4,000, so that delta equals the hero's own score. The stated cause of the −2.61 pp is untested. | Findings 48, 50, 97 | "5 favour, 1 significant deficit"; mark the floor contrast; state the cause as hypothesis |
| R2-P2-3 | Prose-vs-JSON: raw exact p for the outer-role row is 1.907e-06 in the table; the JSON has 1.144e-05. Holm value is correct. | Findings 94 | Correct |
| R2-P2-4 | "Fresh" seeds, "untouched" holdout and "confirmatory" pillars describe data already evaluated in the Round-1 run. Pillar 1 hero numbers are identical to Round 1 (same seeds 42611–42630). The six contrasts and the shift-removed metric were specified afterwards. | Findings 34, 44, 48, 59, 90, 168; `bench…py:14` | Disclose the re-evaluation; draw new Pillar 1 seeds |
| R2-P2-5 | "Clean operator-family signal" and "Operator-Family Gains" overstate Pillar 3. Identity recurrence, which has no operators, ties Procrustes (79.5 / 80.0 vs 80.5 / 82.0). The data show Procrustes preserves the recurrence signal while the other families degrade it. | Findings 59, 187 | Reword |
| R2-P2-6 | Every "p_holm7 = 0.0035" is the resolution floor of a 2,000-draw test (1/2001 × 7). Thirteen families are each corrected separately. | `bench…py:123-150`, `:1293-1316` | Report as "≤ 0.0035"; raise `n_boot`; state family scope |
| R2-P2-7 | No builder script exists for the three trigram-statistics caches (1.5 GB) or the atlas `.npz`, and the trigram caches are not hashed. The listed verification commands cannot regenerate them. I confirmed the trigram caches are train-only. | `cache/`; Findings 113, 222–227 | Add builders and hashes |
| R2-P2-8 | Grid edges remain: γ_nem = 32 is the top edge and still improving (disclosed); zero-prior Ridge `lam_rel = 0.1` is the bottom edge and monotone (not disclosed, bounded by the OLS limit near 704.6). Comparators get a 4-point α grid; Procrustes gets 5 points including 0.45. Gaps of 76+ PPL are not at risk. | `calibrate…py:346`, `:380`, `:416`, `:437` | Extend; disclose |
| R2-P2-9 | The probe overlap check is close to vacuous: all 350 probe strings end in "." with no space, while WikiText text has " .". A punctuation-normalized check also gives 0 / 0, so the claim is true. | `bench…py:1076-1079` | Normalize before matching |
| R2-P2-10 | "0 sweep-level objective decreases" cannot be non-zero. Each accepted update may lower the objective by at most 1e-12, there are 8 operators per sweep, and the threshold is 1e-11. | `pillar1…py:227-234`; Findings 105 | Drop or fix the threshold |
| R2-P2-11 | Stale wording and literals: "Certified Spherical Nematic Relaxation" (library and test docstrings); "Optimal-basis Abelian" (library docstring); a "ZERO labels!" comment on a basis built from role-supervised targets; hard-coded `zero_nn_certified`, `splits_used`, `role_swaps_counterbalanced_50_50`. | `procrustes_gauge.py:3`, `:253`; `test_procrustes_gauge.py:2`; `pillar1…py:534`; `bench…py:1346`, `:1375` | Reword; compute flags |
| R2-P2-12 | Provenance hygiene: every audited artifact is untracked in both repos, so the hashes tie to no commit. The calibration script still deserializes the test split before discarding it. No calibration run log; the bench log has no timestamps. | both repos; `calibrate…py:294-297` | Commit; load only needed splits; log both runs |

Real-data effect of R2-P2-1 on the SRC/ORC stratum (25 pairs, % matched; "as run" is the reported SR column):

| Composer | G12 as run | G12 orientation-correct | Q14 as run | Q14 orientation-correct |
|---|---:|---:|---:|---:|
| `cc_abelian_gauge` | 80 | 40 | 80 | 64 |
| `cc_ridge_linear_unit_rot` | 84 | 60 | 72 | 60 |
| `cc_procrustes_gauge` | 72 | 52 | 52 | 68 |
| `cc_ordered_uv_unif` | 36 | 88 | 68 | 80 |
| `cc_identity_recurrent` | 76 | 72 | 96 | 88 |

On all 100 role swaps, Procrustes is 57% (G12) and 59% (Q14) under orientation-correct removal, so the "honest null" holds.

## 5. Round-1 P2 status

| R1 P2 | Status |
|---|---|
| P2-1 per-arm α | Closed (coarser comparator grid: R2-P2-8) |
| P2-2 grid edges | Partially closed (R2-P2-8) |
| P2-3 KN label and normalization | Closed |
| P2-4 MPS parity | Closed (three arms, mean and max; still the first 2,048 transitions) |
| P2-5 Gauss-Seidel counter, Thm 5a scope | Partially closed (800 checks counted and scoped; R2-P2-10) |
| P2-6 orthogonality scope, abelian joint-all | Closed (new typo: R2-P2-3) |
| P2-7 outer-role deficit | Closed (reported as a contrast) |
| P2-8 Pillar 1 scope disclosure | Closed |
| P2-9 library path vs Pillar 1 path | Closed |
| P2-10 Top-1/MRR, cluster bootstrap | Closed |
| P2-11 "tracking GPT-2" separation | Closed |
| P2-12 power, counterbalancing, overlap | Partially closed (R2-P2-1, R2-P2-9) |
| P2-13 labels and dead code | Closed |
| P2-14 self-attested flags, logs, tracking | Partially closed (R2-P2-11, R2-P2-12) |
| P2-15 Ridge mechanism, ceiling framing | Closed |

## 6. New P0/P1 check

I found no new P0 or P1 beyond R2-P1-1.
- The new arms, calibration and scoring code do what the Findings say.
- Test data does not reach calibration: the benchmark hyperparameters are identical to the val-only receipt.
- Apart from the items above (R2-P2-3 and the "Counterbalancing moved…" sentence), every Findings number I checked matches the JSON to the stated rounding.

## 7. Conditions to close

1. **R2-P1-1:** reword Findings line 49 and the "all 6 fair contrasts" header, or re-run the abelian arm with an optimized commuting basis; fix the three "jointly fitted / refines" docstrings.
2. **R2-P2-1 and R2-P2-3:** fix or drop the Pillar 4 SR columns, delete the counterbalancing sentence, correct the raw p.
3. **R2-P2-4 and R2-P2-7:** relabel "fresh / untouched / confirmatory"; add builder scripts and hashes for the caches.

Item 1 is the only blocker for a clean PASS. A compact copy of this verdict is in the plan file at `<HOME>/.claude/plans/perform-round-2-of-mossy-hearth-of-32c5d55f-4a18-4c04-9c5c-abb3bcc30f18.md`; the plan-approval tool is not available in this session, so I am ending with the report itself.
