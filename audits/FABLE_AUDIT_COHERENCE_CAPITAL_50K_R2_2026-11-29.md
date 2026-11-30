# Round-2 Audit: 50,257-Word Coherence Capital Text Manifold (Findings v2.0.0, receipt v1.2.0)

**Date:** 2026-11-29 · **Auditor:** Claude Fable 5.2 · **Baseline:** `FABLE_AUDIT_COHERENCE_CAPITAL_50K_2026-11-29.md`

## 1. Verdict

**PASS (0 P0, 0 P1), with 10 P2.**

All five Round-1 P1s are closed. The v1.2.0 receipt reproduces exactly from the code on disk, and I found no P0 or P1 regression from the remediation. The P2s are disclosure and wording gaps; none changes a headline result.

No repository file was modified. The session was in plan mode, so I did not run the `agent_context_sync.sh` / `agent_registry_check.sh` scripts (they write). The only file written is a short follow-up plan at `~/.claude/plans/perform-an-independent-ruthles-calm-codd-of-badba393-947f-45c5-9875-564857129cec.md`. I did not write `FABLE_AUDIT_COHERENCE_CAPITAL_50K_R2_2026-11-29.md` (0 bytes on disk); this message is the report.

**What I ran independently**

- **Full benchmark re-run in memory** (receipt write intercepted, 1,233 s): 1,004 values compared against the v1.2.0 JSON, 0 non-timing differences. Only the 30 wall-time fields differ.
- **Tests:** 33 passed in 2.16 s (5 in `test_sparse_coherence_capital.py`).
- **Hashes:** all five SHA-256 values in the receipt match the files on disk, and the Findings prefixes match the receipt.
- **Findings against receipt:** 466 table values checked by script, 0 mismatches. Prose numbers, ratios, v1.0/v1.1 citations and Holm-10/Holm-8 adjustments checked by hand, all correct apart from the two wording slips in P2-3 below.
- **Fresh holdout rebuilt:**
  - Blocks 1001..1202, 116 blocks, 400 unique sentences, 0 `<|endoftext|>` strings or token ids.
  - 0 overlap with val.
  - 0 overlap with the actual v1.0/v1.1 dev-test sentences. I reconstructed the old extractor; it reproduces Round 1's 71/400 and 173/800 counts exactly.
  - 293/400 reversed round-trips, as disclosed.
- **Single-run evidence:** the benchmark was last edited at 16:47:06 and the receipt was written at 17:09:12 with a 1,311 s wall time, so the run started right after the last edit. The receipt's script hash equals the file on disk. The fresh split was evaluated once by the authors.
- **One new control run**, reported under P2-4.

**Not done:** Lean was not rebuilt (19 declarations, 0 `sorry` by grep). I did not re-derive the SPPMI caches from raw text.

## 2. Round-1 Closure Status

### P1

| ID | Status | Evidence |
|---|---|---|
| **P1-1** scale-matched fixed-γ baseline | **Closed** | `fixed_gamma_matched_lohe` (γ = 20,007.69, 50 steps, same seed and init) scores 61.05% / 87.40%. `CC_sym_p0.5` scores 60.80% / 88.40%: +1.00 pp Top-10 (`p_holm10` 0.2024), −0.25 pp Top-1 (0.7956). Wording is now "matches an oracle scale-matched fixed-γ Lohe"; "decisive rescue" is gone. See P2-4 for a matrix mismatch that does not change the conclusion. |
| **P1-2** SVD fold-in baseline | **Closed** | Fold-in maths is correct and consistent with `emb_from_dir_svd`. Both atlases use 80 steps. Receipt: 81.60% vs 86.20% Top-1, a −4.60 pp gap stated in three places. Drift is described as a design invariant. |
| **P1-3** fresh holdout and history | **Closed** | Split verified as above. The Part 2 contrast family is identical to v1.1 (same 8 ids). v1.0's `cc_jw05_bath_vs_mean` −6.25 pp (`p_holm6` 0.0030) is disclosed and v1.1 p-values are labelled exploratory. See P2-1 and P2-2 for two residual disclosure gaps. |
| **P1-4** Findings against receipts | **Closed** | All five Round-1 discrepancies are fixed. Token-0 norms are now in the receipt and reproduce exactly. Every table value and SHA prefix matches. |
| **P1-5** unsupported inferences | **Closed** | Organ 4 is framed as "an open **hypothesis** to be tested empirically". "Proving semantic manifold recovery" is replaced by token-similarity transfer on a lexical pooling task. "Solves Organs 1–3" is replaced by a capabilities-versus-gaps list. |

### P2

| ID | Status | Note |
|---|---|---|
| **P2-1** centred 2×2, baseline-atlas controls, ties | Closed | Leave-one-out centring is implemented as Round 1 defined it. `rand__ordered_uv_unif` and `dir_svd__ordered_uv_unif` are added. Order-invariant arms show 0.5 on all order fields (assigned by mode, not measured). |
| **P2-2** vacuous flags | Partial | `lean_bound_satisfied` is caveated. The independent float64 check exists only as a unit test on a 24-node graph. `monotone_legal_all = True` is still cited without a caveat (line 146). |
| **P2-3** convergence and step budgets | Partial | Budgets are unified and "not run to full numerical equilibrium" is stated. Retrieval against step count is still not reported. |
| **P2-4** dead `tol` | Closed | Early exit works (test passes). `CC_sym_p0.5` is unchanged from v1.1 (`n_spmm` 67, logC 17.946), so it did not cut the production run short. |
| **P2-5** scale-invariance wording | Closed | Shortened config, float32 floor and absolute insertion tolerances are all disclosed. |
| **P2-6** test gaps | Mostly closed | Added: float32 path, finite-difference gradients, all-row drift, odd `dim`, `degree_norm` refusal, single-fibre tokens, CSR non-mutation. Remaining: the gradient test checks the formula, not the solver's code path; thresholds are still `< 0.99`. |
| **P2-7** Part 1B disclosure | Closed | Line 74. I confirmed the 500 words have train count min 474, median 1,071. |
| **P2-8** statistics | Partial | Floor, single seed and block structure are disclosed; the p=0.5 Top-1 claim is now correctly "n.s. after Holm-10". See P2-2 below for the article count. |
| **P2-9** sentence hygiene | Closed | Verified independently. |
| **P2-10** like-for-like distances | Closed | Both sides are val-centred; 27× and 36× are correct; "1,039×" is gone. |
| **P2-11** sink is known, also in GPT-2 L6 | Closed | Cited as known (Sun et al., 2024); both layers are reported with receipted norms. |
| **P2-12** bath inert, hand-set constants | Closed | Reported as a negative; three of four constants are listed (`rep_scale = 2.0` is not). |
| **P2-13** provenance and code items | Mostly closed | Hashes, "randomized" label, docstring, CSR copy and `bath_cov` guard are all fixed. There is still no builder script for the `wt103_pool49m_*` caches in the repository. |

## 3. Remaining Findings

### P0 Critical

None.

### P1 Material

None.

### P2 Minor

**P2-1. Part 1A's iteration history is not disclosed.** Findings lines 48, 53, 75-77.
- The same 2,000 held-out words were used in v1.0, v1.1 and v1.2.
- Between v1.1 and v1.2:
  - the p=0.75 and p=1.0 budgets went from 60 to 80 steps;
  - the family went from Holm-8 to Holm-10;
  - the lead arm moved from p=0.5 to p=1.0.
- `CC_dirJW_p1.0` vs `G3_dir_svd_unit` Top-10 was −1.40 pp (`p_holm8` 0.027) in v1.1 and is −0.90 pp (n.s.) in v1.2.
- These changes were requested by Round 1, and the Findings still report the gap with its interval, so no conclusion flips. The history is disclosed for Part 2 only.
- Line 48 ("All headline findings are confirmed … fresh … holdout") reads as if it covers Part 1.
- **Fix:** add one disclosure line, label Part 1A p-values exploratory, and scope line 48 to Part 2.

**P2-2. The fresh holdout is 400 sentences from 4 articles.** Line 77 says "116 blocks".
- Counts: 2003 Pacific typhoon season 207, Battle of Dürenstein 133, Oxaziridine 33, Brock Lesnar 27. 85% come from two articles (the dev-test split had 7).
- Every arm, baselines included, dropped 3 to 10 pp from dev-test to fresh, which is consistent with article-level variance.
- The +34.83 pp effect is safe. The "tie" intervals of about ±1 pp are conditional on these four articles.
- **Fix:** state the article count. Test blocks 1203..2891 are untouched (about 38 more articles) if a wider confirmation is wanted.

**P2-3. Two wording slips in the Findings.**
- Line 51: "raw `SPPMI_sym` scale is ~20,008". 20,007.69 is the self-determined γ. The matrix Frobenius norm is 6,493.
- Line 76: "blocks 0..227" is 1..227, and that range is not in any receipt.

**P2-4. `SPPMI_sym` is not a symmetric matrix, and the same-factor contrast uses two different matrices.** Bench lines 111-119; solver line 169.
- Relative asymmetry ‖S − Sᵀ‖ / ‖S‖ is 34%; 5.06M of 14.33M entries have no mirror.
- `CC_sym` symmetrises it. The fixed-γ arms and `G2` use it raw, and the fixed-γ arms also use a fixed 0.4 step with no acceptance test.
- I ran the matched fixed-γ arm on `0.5 * (S + Sᵀ)`: 61.15% / 88.15% / 0.7071. The gap to `CC_sym_p0.5` becomes +0.25 pp Top-10 and −0.35 pp Top-1.
- The "matches" conclusion holds and is tighter than the receipt's +1.00 pp.
- **Fix:** disclose the asymmetry, and optionally run the baseline on the symmetrised matrix.

**P2-5. The like-for-like symmetric comparison is in the table but not the prose.**
- `CC_sym_p0.5` trails `G2_pmi_svd_unit` by 4.85 pp Top-10 and 8.35 pp Top-1 (untested).
- "Beats PMI-SVD" is directed Coherence Capital against symmetric SVD. Against SVD on the same input, Coherence Capital trails in both families.
- The Executive Summary does say "symmetric `G2`" and reports the `G3` gap, so this is emphasis, not misstatement.

**P2-6. "Matching Dir-SVD" at sentence level rests on a near-ceiling metric.** Lines 61, 219.
- Top-10 is 98.75 to 100% on two of three layers.
- On Top-1, `cc_jw05__mean` trails `dir_svd__mean` on all three layers (1.25 / 3.75 / 3.50 pp, untested).
- The table shows this; the summary does not.

**P2-7. The role-swap negative is worded more strongly than N = 10 supports.** Lines 65, 217.
- "Directly establishes … fail" sits next to 9/10 on GPT-2 L12 and 4/10 on Qwen L14.
- The distance ratio supports "much weaker than the LLMs", not a demonstrated failure.

**P2-8. Tier-2 atlas comparisons are untested.** Lines 62, 214.
- "+9.00 to +14.75 pp" over the random atlas and "0.75–5.25 pp" behind `dir_svd` have no paired tests.
- The random atlas alone reaches 62.5 to 68.75% centred, so much of the order signal comes from the positional phase, not the atlas.

**P2-9. Timing ratios are single runs on a loaded machine.**

| Ratio | Receipt | My re-run |
|---|---:|---:|
| Fold-in vs Coherence Capital insertion | 5.3× | 3.9× |
| `frozen_bath` vs `mean` latency | 28× | 19× |
| `ordered_causal` vs UV phase latency | 17× | 30× |

**P2-10. Residuals carried over from Round 1.**
- The receipt does not record actual outer steps or an independent float64 `log C` (P2-2).
- No retrieval-against-step-count curve (P2-3).
- No cache builder script (P2-13).
- The gradient test does not exercise the solver's own gradient code (P2-6).
- "Full 50,257-word": 4,720 token ids never occur in the pool and get random vectors, and retrieval is scored on the top-10,000 by frequency (disclosed in §1, not in the summary).
- Stale benchmark docstrings ("49.15M train tokens", "article-disjoint", "fixed-gamma=10").
