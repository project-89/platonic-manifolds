Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 3 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Round-1 Adversarial Audit — Track B Compositional Algebra Closure (`v1.0.0`)

**Auditor:** Claude Fable 5.2 · **Date:** 2026-11-30 · **Mode:** read-only. Nothing in any repo was written; all checks ran in memory on CPU with `PYTHONDONTWRITEBYTECODE=1`. The existing `FABLE_AUDIT_TRACK_B_R1_2026-11-30.md` (211 bytes, a CLI sign-in warning) was left untouched.

## Overall Verdict: **CONDITIONAL PASS**

Every number in the results JSON reproduces bit-for-bit, I found no leakage, and all statistics are correct. The three conditions are prose and scope fixes; none needs a re-run of the benchmark.

## Severity table

| Severity | Count | Summary |
|---|---:|---|
| **P0** | 0 | — |
| **P1** | 3 | B1 "ANY commuting family" scope; B2-(i) exploratory claim overstated and one sentence false; B3 "4/8 PASS" counts three contrasts an identity operator also passes |
| **P2** | 10 | Provenance, unflagged deviations, missing controls, reporting nits |

## Independent verification

| # | Check | Result |
|---|---|---|
| 1 | 9 SHA-256 digests in JSON vs disk | All 9 match. `procrustes_gauge.py` is in the sibling repo `project89/coherence-lattice/platonic-manifolds` and is clean at commit `f1182af`. |
| 2 | Log timestamps vs JSON | Match: start `07:49:55.166929Z`, end `08:04:58.011338Z`, `903.86s`. |
| 3 | Full re-run, Part B1 (all 20 seeds) | 0 mismatches against the JSON, max abs diff `0.0`. |
| 4 | Full re-run, Parts B2-(i), B2-(ii), B3 (output redirected to memory) | 0 mismatches, max abs diff `0.0`. |
| 5 | CPU-only | During my re-run every model sat on `cpu` and MPS allocated 0 bytes. The script has its own CPU extractor and never calls the MPS helpers in `bench_organ4_procrustes_50k.py`. |
| 6 | Exact Wilcoxon (my own `2^20` DP) and Holm-6 | `p = 2/2^20 = 1.9073e-06`, Holm `1.1444e-05`, 20/0/0 on all six. Matches. |
| 7 | Commutativity ≤ `1e-12` | Max `1.198e-13` over all three commuting arms, both operator banks, 20 seeds. Order/interaction diffs ≤ `4.909e-14`. Scores are exactly `0.5` and `1/6` in every seed. |
| 8 | DOF accounting | `O(4)^4`: 24 continuous. `SO(2)^24 ⊂ O(48)`: 24 continuous. `SO(2)^24 × O(1)^8 ⊂ O(56)`: 24 continuous + 8 binary. |
| 9 | Is the gradient oracle a strawman? | No. At 220 steps 1-step cos is 0.966–0.971 and 2-step MSE is 0.034–0.039 against an irreducible 0.026–0.030 for any model with `pred(AB)=pred(BA)`. It is not fully converged (see P2-8). |
| 10 | Break attempt A: commuting family with position-indexed operators | **Breaks the wording.** See P1-1. |
| 11 | Break attempt B: token-tied commuting family with per-step normalisation | **Breaks the wording.** See P1-1. |
| 12 | `lam*` and `tau_pure` calibration | Val-only. Reproduced `0.65` and `0.556014` (n=672). Split is 601/199, article-disjoint, 15 select articles. |
| 13 | WikiText overlap | 560 probe strings: 0 val / 0 test hits. The 1,160 strings the script does not check (B2-(ii) splits, B3 neutral sentences): 0 / 0. My positive control: 50/50 real 8-word windows detected in each split. Val∩test sentence overlap: 0. |
| 14 | Tier 2 unseen-noun/verb leakage | 0 content-word overlap between cal and test; 0 shared sentences; all fits use cal only. |
| 15 | Holm-4, Holm-8 (B2-i), Holm-6 (Tier 2), Holm-8 (B3) | All recomputed; all match. |
| 16 | NPD span recovery | `8/80`, `5/40`, `0/80`, `0/40`, cal_d1 `13.5%`, test_d1 `20.0%` — reproduced. |
| 17 | B3 word sets | 120 / 40 / 80 / 40 / 40 unique words, pairwise disjoint, 0 negation-prefix pairs. |
| 18 | B3 invariants | `det = -1` on both fibers (slogdet sign −1, one −1 eigenvalue each). Orthogonality and `‖R²−I‖_F` are `3.519e-15` (U) and `8.676e-15` (W). |
| 19 | `1.002e-07` vs `4.326e-16` | Explanation confirmed. Applying no operator at all gives the same `1.002e-07` against the float32-stored `Z_concat`; against the float64 recomposition the true word-level error is `1.736e-15`. |
| 20 | B3 val sweeps and hero word-level numbers, recomputed from the atlas | All match the JSON to 6 decimals. |
| 21 | Prose diagnostics | `7.36%`, `30.05%`, `0.5140`, `0.4710`, `0.04653 > 0.03005` — all reproduced. |
| 22 | Break attempt on contrast 8 (is it just noun vs adjective?) | Claim survives. 49 non-polar adjectives retain `0.9838`, against polar `0.9661` (p = 0.0015) and nouns `0.9893`. |
| 23 | Prose vs JSON | Every cell of the B1, B2-(i), Tier 1, Tier 2 and B3 tables, the three contrast tables, the per-stratum list, the executive summary and the digest table matches. The exceptions are the false sentence in P1-2 and the nits in P2-8. |

## P1 findings

### P1-1. The B1 theorem is correct but the prose claims more than it proves
- **Where:** Findings lines 49–51, 77–83, 108, 239; prereg lines 65, 71.
- **Claim:** "ANY commuting orthogonal family … is pinned to exact `50.00%` / `16.67%`"; "Non-Commutativity Is Strictly Necessary"; "Closing `R2-P1-1` Permanently".
- **What holds:** For one operator per token type, an exactly linear recurrence and a shared linear readout, the algebra is right and the numbers are exact.
- **Counter-example A (position-indexed operators):** an abelian `SO(2)^24 ⊂ O(48)` family with operators `R[k, position]` and max commutator `9.9e-14` across all 12 operators. On five seeds (52001–52005), each mean:

  | Training nouns | B1-a order 2×2 | 360-way top-1 |
  |---|---:|---:|
  | All 32 (as the paper's oracle) | 100.0% | 97.9% |
  | Cal nouns 0..19 only, tested on unseen 20..31 | 99.9% | 92.2% |

- **Counter-example B (normalised recurrence):** the same token-tied commuting family as the paper's, with one per-step normalisation, max commutator `1.1e-13`. On B1-b Noun×Order interaction it scores **74.8%** trained on all nouns and **62.0%** on unseen nouns, not 50.00%. Without the normalisation my replica gives exactly 50.00%.
- **Why B matters:** the production composer `transport_sentence_bidirectional_gauge` (`procrustes_gauge.py:390`) normalises every step. The B1-b lock therefore does not transfer to the composers used in B2, B3 or CONV-013.
- **On R2-P1-1:** B1 does not overturn the 93.43% witness. It replaces the metric with two on which commuting families are at chance by construction. That is a clean separation, but it is a narrower statement than "permanently closed".
- **Fix:** scope the three passages to "position-independent token-tied operators under an exactly linear recurrence with a shared linear readout". State both exceptions. Reword law 1 from "strictly necessary" to "necessary within this model class".

### P1-2. The `cc_fiber_bundle_base_plus_identity` result is labelled exploratory but written as a headline, and one sentence is false
- **Where:** Findings lines 47, 55, 60, 238–240.
- **False sentence (line 55):** "simultaneously leads EVERY arm on EVERY LLM-aligned metric". The table at lines 125–133 and list at 136–140 show it does not:

  | Metric | `fb_identity` | Better arm |
  |---|---:|---|
  | Role-100 SRC25 SR, G12 | 84.0% | `cc_ordered_uv_unif` 88.0% |
  | Nested-60 raw, G12 | 65.0% | `cc_identity_recurrent` 81.7%, `cc_procrustes_gauge` 68.3% |
  | Nested-60 raw, Q14 | 83.3% | `cc_ordered_uv_unif` 85.0% |
  | Nested-60 `depth2`, G12 | 65.0% | `cc_ordered_uv_unif` 85.0% |
  | Nested-60 `embedded_src_orc`, Q14 | 85.0% | `cc_identity_recurrent` 90.0% |

- **Framing:** the "(reported strictly as an exploratory finding…)" label is present, which is correct. It is contradicted by "breakthrough discovery", "exploding", and by listing it as one of "four exact laws" (line 238). No test was run on it.
- **My post-hoc tests** (same bootstrap function, per-item vectors captured in the re-run; uncorrected):

  | Contrast | Δ | 95% CI | p |
  |---|---:|---|---:|
  | Role-100 SR vs `cc_identity_recurrent`, G12 | +30.0 pp | [+19, +40] | 0.0001 |
  | Role-100 SR vs `cc_identity_recurrent`, Q14 | +30.0 pp | [+18, +42] | 0.0001 |
  | Nested-60 SR vs `cc_identity_recurrent`, G12 | +10.0 pp | [−3.3, +23.3] | 0.21 |
  | Nested-60 SR vs `cc_identity_recurrent`, Q14 | +11.7 pp | [+1.7, +21.7] | 0.068 |
  | Nested-60 SR vs `cc_ordered_uv_unif`, G12 | +1.7 pp | [−10.0, +13.3] | 1.0 |
  | Q14 Top-1 vs `cc_identity_recurrent` (33 articles) | +0.75 pp | [−0.25, +1.76] | 0.37 |

  The Role-100 gain is solid. The Nested-60 and Q14-retrieval "leads" are not distinguishable from simpler existing composers.
- **Mechanism:** the "rotational drift" explanation (line 60) is untested. The permuted null speaks to lexical binding of the operators, not to drift.
- **Fix:** delete the "EVERY arm on EVERY metric" sentence; drop "breakthrough", "exploding" and "exact law"; report the Role-100 gain with its CI as a hypothesis for a fresh preregistered test; mark the mechanism as conjecture.

### P1-3. Three of the four B3 "passes" are passed by doing nothing
- **Where:** Findings lines 66–69, 225–232, 242; `bench_track_b_compositional_algebra.py:1797-1802`.
- **Mechanism:** the hero arm deletes the `" not"` token and reflects the next word. The baseline it is compared with keeps `" not"` as a lexical token.
- **Control I ran:** delete `" not"` and apply `R = I`. The sentence embedding is then identical to the un-negated one, so its bidirectional Δcos is exactly `0.0`.

  | Contrast | Hero `R_not` | Identity (delete only) |
  |---|---:|---:|
  | 1. vs `cc_procrustes_gauge` | +0.062430 | +0.063155 |
  | 4. vs GPT-2 L12 | +0.010754 | +0.011479 |
  | 5. vs Qwen2.5 L14 | +0.024345 | +0.025070 |

  All identity deltas have p = 0.0001. The hero itself is nominally below identity (`−0.000725`, CI [−0.0018, +0.0003], p = 0.19).
- **Consequence:** only contrast 8 (neutral-vs-polar selectivity) is attributable to the reflection, and it does survive my confound probe (row 22). The text half-says this ("removes lexical `not` drag"), but the headline "`4/8` HOLM-8 PASS" and law 4 credit `R_not`.
- **Fix:** add the delete-only identity row to the table. Relabel contrasts 1, 4, 5 as a token-deletion effect. Headline as "1/8 attributable to the reflection, 3/8 scope effect also achieved by identity, 4/8 null".

## P2 findings

| # | Finding | Where | Fix |
|---|---|---|---|
| P2-1 | Every Track B artifact is untracked in git, so the prereg hash is anchored only by the run that used it. Timestamps are consistent with the stated order: prereg `00:40:00`, bench created `00:47:40`, byte-compiled `00:48:50`, edited `00:49:13`, run `00:49:55–01:04:58`. The `bench_organ4_procrustes_50k` pyc first appears at run start, which supports "single first run" but does not prove it. | Experiment dir | Commit prereg before running; record the commit in the JSON |
| P2-2 | "Zero modifications to protected directories" is not literally true. 18 files changed in the three directories between 00:31 and 01:34, all by name from other workstreams (Paper 04, fiber-bundle LM v0.5.0, Gate 23B). No Track B script writes there. One of them, `zero_nn/__init__.py` (uncommitted, now importing an untracked `fiber_bundle_lm.py`), is on Track B's import path. | `platonic-manifolds/zero_nn/__init__.py` | State the tree was dirty; commit before runs |
| P2-3 | Unhashed dependencies: `zero_nn/__init__.py`, `procrustes.py` (Holm), `bench_organ4_procrustes_50k.py` (bootstrap, retrieval, bank solver), `organ4_pillar1_r_super_npd.py` (Wilcoxon), the token `.pt`. `device_enforced` is a constant string, not a measurement. | `bench…py:2756-2769` | Hash them; record observed device |
| P2-4 | Deviations not flagged as such. (a) Tier 2 uses a 12-D SVD projection embedded in 64-D, not the prereg's 64-D SVD subspace. (b) The Tier 2 family tests in-sentence joint only; the prereg also names 40-way decoding, where NPD is 0.8% vs flat 3.3% on d1 and every arm is 0.0% on d2. (c) Tier 1 runs 7 composers including an unlisted `cc_abelian_gauge`. (d) The relativizer peeler adds a "skip if next token is a relativizer" rule. (e) Contrast 8 uses a permutation p, not bootstrap. (f) The log says "600/200" for a 601/199 split. | `bench…py:1327`, `:1651-1659`, `:1271`, `:1008`, `:2350`, `:2489`; prereg 101, 121, 130, 168 | List all as deviations in the Findings |
| P2-5 | Contrast 3 compares against the forward-tuned shift (η = 0.2) on a bidirectional metric. The bidirectional-tuned shift (η = 0.1) scores `−0.000662`, nominally better than the hero's `−0.000725`. Verdict stays null. | `bench…py:2327`; Findings 227 | Use the bidir-tuned arm or report both |
| P2-6 | The word-level double-negation field fails the prereg's `≤ 1e-14` gate as coded, because the check compares against float32 `Z_concat`. The true value is `1.736e-15`. | `bench…py:2013`; prereg 149 | Compare against `[U/√2, W/√2]` in float64 |
| P2-7 | Tier 2 controls. The NPD arm has three fitted banks against one for flat, and no span-deletion-only arm, so the gain cannot be attributed to `R_super` folding. The abelian arm uses a fixed Schur basis, the same weak comparator class R2-P1-1 was about, so "NPD vs abelian" is not a commutativity result. MatrixSubj is always the first noun. On EmbSubj at d1 flat beats NPD (66.2% vs 64.6%); on MatObj the identity baseline beats NPD (97.9% vs 82.5%, not tabulated). | `bench…py:1472-1503`; Findings 166–172 | Add span-deletion arm; label the abelian arm "fixed-basis heuristic"; tabulate MatObj |
| P2-8 | B1 nits. "32 DOF" mixes 24 continuous with 8 binary. The oracle is not converged at 220 steps: at 1000 steps 1-step MSE falls a further 15–24% and cos rises to 0.970–0.978, so "empirical ceiling" holds only for the order metrics. Quoted commutator/orthogonality maxima are bank A only (bank B: `1.198e-13`, `1.527e-13`). The "Zero-NN ≤ 8.93e-15" note omits `comm_heuristic_O16` at `1.387e-14`. The six p-values are the floor for "20 seeds above a constant". | Findings 51, 94–95, 108; `bench…py:296` | Reword |
| P2-9 | Tier 1 ridge λ is `0.1`, the bottom grid edge, in all 14 fits; not disclosed although other grid edges are. EmbSubj 2-way is 47–59% for every composer, close to the 50% chance level. | `bench…py:1254`; Findings 151–159 | Disclose; extend grid |
| P2-10 | Hygiene and wording. The prereg's "positive overlap control confirmed True" is not in the script or JSON. The script's check skips 1,160 strings. One SRC/ORC pair ("The guard that saw the thief…") is in both Role-100 and Nested-60. "Non-morphological" is loose: `explicit/implicit`, `external/internal`, `superior/inferior`, `maximum/minimum`, `positive/negative` are prefix alternations. Cal word "near" appears in two test frames. Word-level 80-way top-1 is 47.5% with no operator (hero 50.0%, random 48.25%), and `pairwise_flip_acc` is `0.0` for every arm; neither is reported. | `track_b_probes.py:465-474`; prereg 53; Findings 215 | Add the control and the baselines; reword |

## Conditions for PASS
1. Scope the B1 wording as in P1-1.
2. Remove the false sentence and the headline framing in P1-2.
3. Add the identity row and restate the B3 headline as in P1-3.
