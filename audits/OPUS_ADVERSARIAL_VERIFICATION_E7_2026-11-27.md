# E7 v1.1.1 Post-Run Adversarial Verification

**VERDICT: CONDITIONAL PASS**

Every confirmatory number, CI, p-value and Holm-adjusted p in `FINDINGS_E7.md` matches the raw JSON, and every gate outcome is reported correctly. I also recomputed the per-recipient exact McNemar values from the raw 0/1 records in `e7_eval_*.json`, and they match.

| Hypothesis | Outcome |
|---|---|
| H-E7c.1 | PASS |
| H-E7c.2 | FAIL / INCONCLUSIVE |
| H-E7b.1 | FAIL |
| H-E7b.2 | PASS |
| E7a | FAIL / INCONCLUSIVE |

There are no P0 blockers. FINDINGS still should not be released until 11 P1 items are fixed. They fall into three groups:
- **Cherry-picking.** Three of the four pre-registered E7a marginal diagnostics are left out, and one of them contradicts the narrative.
- **A missing mandatory disclosure.** The document never says the Procrustes maps are fit on each recipient's own hidden states.
- **Wording the pre-registration doesn't license.** This includes "proves", "tied" for an INCONCLUSIVE contrast, a post-hoc qwen g4 citation, causal "because" explanations, one-sided p-values, and "!".

## P0 Blockers
None.

## P1 Required Wording / Numeric Edits

### P1-1 — E7a: 3 of 4 pre-registered marginal diagnostics are omitted
FINDINGS reports only `P106_PRIM_vs_PN1` (+23.08 pp, p = 0.0006). PREREG §2 lists all four:

| Diagnostic (prereg expectation) | Raw JSON | Status |
|---|---|---|
| `P27_PRIM_vs_PN1_pos_ctrl` (PRIM ≈ PN1) | 7.69% vs **20.00%**, **−12.31 pp**, CI [−24.62, −1.54], **p = 0.0486**, n = 13 | **Fails in the reverse direction.** On falcon3_7b, PN1 scores 61.54% vs PRIMARY 30.77%. |
| `P27_PRIM_vs_PN2_country_spec` (PRIM > PN2) | 1.18% vs 4.71%, −3.53 pp, CI [−10.59, 0.00], p = 0.713, n = 17 | Fails |
| `P106_PRIM_vs_PN2_pos_ctrl` (PRIM ≈ PN2) | 27.06% vs 15.29%, +11.76 pp, CI [−7.06, +28.24], p = 0.223, n = 17 | INCONCLUSIVE |

The P27 positive control directly undercuts the §4.2 claim that redaction "stripped nearly all country-specific signal." On the same 13 pairs, another same-country person's Z steers citizenship to 20% (61.5% on falcon), while PRIMARY reaches 7.69%. If redaction had removed the country signal, that couldn't happen.

**Required edits:**
- Report all four diagnostics, each with its n and INCONCLUSIVE flag.
- Retitle "Clean Diagnostic Cause (Double Dissociation)" as exploratory and mixed, n = 13–17.
- Present the redaction explanation as a hypothesis, not a finding.

### P1-2 — Mandatory disclosure missing: Procrustes is fit on recipient hidden states
The document says "zero text, zero drug names, zero neural networks … one … Procrustes map". It never says that each recipient has its own map, fit on that LLM's hidden states for train prompts containing the entity names.

**Required edits:**
- Add this scope box to the header and to §2.1:

  > "Zero-NN" applies to Z construction only. Each of the 5 maps R_m: Z → H_m is fit in closed form on recipient m's own hidden states for 203 (E7c), 216 (E7a) or N_anc (E7b) name-bearing train prompts. The alignment therefore uses LLM representations of train names as supervision.

- Change "one map" to "one map per recipient."

### P1-3 — The qwen "g4: 17.7%, 9.8e-4" note is test-set peeking
The number itself is correct: 14/79 correct, McNemar 14:0, p = 9.77e-4. But PRIMARY was val-selected at g10. Showing a non-selected γ's test result in the confirmatory per-LLM table implies qwen "would have passed."

**Required edit:** remove it, or move it to an exploratory footnote labelled "not val-selected, post-hoc, no bearing on H-E7c.1."

### P1-4 — Null (c) is called "tied", but it is INCONCLUSIVE, and its n is wrong
The raw JSON has n_pairs = **78**, not 79. On those 78 pairs, PRIMARY scores **35.13%**, not 34.68%. The contrast is −5.38 pp, CI [−13.33, +2.82], with `inconclusive: true` because the CI spans both 0 and −0.10.

**Required edits:**
- Restate the Null (c) result with n = 78, PRIMARY = 35.13%, and the INCONCLUSIVE flag.
- Change "tied k-means quant" to "not significantly different (CI [−7.34, +3.80])." That CI is not inside the ±0.05 equivalence margin, so "tied" claims an equivalence the data didn't show.

### P1-5 — The class-centroid result is spun as a "boost"
"Collapsing … into 12 class centroids actually boosts live steering by +6.33 pp" is misleading. `Z_mol_classcent` builds its centroids from train ATC labels, so it is a label-informed quantizer. It also beat PRIMARY on val (0.483 vs 0.450).

**Required edits:**
- Replace the sentence with:

  > A label-informed 12-class centroid quantizer outperformed PRIMARY by 6.33 pp (CI [−11.65, −1.01], p = 0.0188). On this cohort, PRIMARY's molecule-level geometry adds no detectable steering value beyond class identity.

- Note that classcent ≥ PRIMARY on 4 of 5 recipients. The only exception is falcon (54.43 vs 55.70).

### P1-6 — The novel-scaffold subset is reported selectively
§2.1 cites `nullB_NOVEL_SCAF` (+12.94 pp). On the same 17 pairs, the name control beats PRIMARY: 15.29% vs **31.76%**, −16.47 pp, CI [−32.94, +1.18], p = 0.077. That appears only as a table row, annotated with the unverified explanation "(INN stems present)."

**Required edits:**
- Report both contrasts together in §2.1.
- Drop the INN-stem explanation or label it as a hypothesis.

### P1-7 — One-sided p-values and "!" in the confirmatory matrix
- **One-sided p-values.** Remove one-sided p = 0.042 / 0.046 from the matrix and from §2.1. The pre-registered Holm correction uses the two-sided values (0.0838 / 0.0926), and those reproduce p_holm = 0.2514.
- **NAME_KNN_WRONG.** This line needs three changes:
  - Drop the "!".
  - Add `n = 26 < 30, INCONCLUSIVE`; the JSON flag is true.
  - Note the selection-on-comparator bias. The subset is defined by the name control's zero-LLM kNN being wrong, so the name arm is disadvantaged by construction.
- **Exploratory N16/N128.** Drop the "!".

### P1-8 — E7a matrix and §4.2 overclaims
- **P106 result.** It needs `n = 13, marginal diagnostic, INCONCLUSIVE`.
- **"Transferred strongly across all 5 LLMs."** The per-recipient PRIMARY P106 values are 27.0 / 33.0 / 28.7 / 23.5 / 27.0%. All five are above both Haar and the name control, so the direction holds, but no test was run. Say "descriptively above Haar (9.57%) and name (6.96%) on 5/5; untested."
- **Haar floor.** State that PRIMARY's P27 (4.35%) and conjunctive (0.87%) scores are below the Haar random floor (6.09% and 1.74%).
- **ORACLE row.** Change "Proves" to "Shows."
- **D\* = 32 on 4/5.** This is correct: falcon, gemma, llama and qwen chose 32. Add that mistral chose 64, and that D\* was selected on only 2 val pairs, which is effectively unselected.

### P1-9 — E7b causal language goes beyond the allowed wording
- **"Exact chance" and "matching our Lean 4 formal obstruction."** Replace both with the pre-registered wording: "consistent with a discrete domain-permutation symmetry barrier at zero anchors." The Lean theorem `block_domain_swap_obstruction` does exist, but an empirical null can only be consistent with it, not match it.
- **"K = 5."** Verify it or cite a source. The fresh-test leak meter lists 4 domains (D2, D3, D4, D6).
- **N32 tie.** The claim that it happened "because D = 31 truncation acts as helpful spectral regularization on falcon3_7b" is untested and incomplete. The per-LLM ICP − Dmatched deltas are:

  | Recipient | Delta |
  |---|---|
  | falcon3_7b | −2.96 pp |
  | gemma2_9b | +0.54 pp |
  | llama3_8b | +1.76 pp |
  | mistral_7b | +0.69 pp |
  | qwen25_7b | −0.69 pp |

  Rewrite as "post-hoc; driven mainly by falcon, with qwen also negative; mechanism untested."

### P1-10 — The "Allowed Wording" heading is misapplied in §2.1
PREREG §4 licenses its sentence only if H-E7c.1 and H-E7c.2 both pass *and* PRIMARY ≈ classcent. Neither condition holds. The truncated sentence in FINDINGS is a reasonable author adaptation, but it is not pre-registered text.

**Required edits:**
- Retitle §2.1 "H-E7c.1-only scoped statement (prereg defines no locked wording for this case)."
- Change "What E7c Confirmatively Proves" to "What H-E7c.1 confirms."

### P1-11 — The pre-registration was amended in place without a version bump
Commit `41a6b6f57` changed the harness-hash row of the locked prereg to "v1.1.1 — smoke-test bs=1 BF16 P1-9 check." The header still says `version: 1.1.0`, and there is no amendment log. The results JSON also still reports `"version": "1.1.0"`.

**Required edits:**
- Bump the prereg to v1.1.1 with a dated amendment entry recording the threshold change from §3 below (made after the smoke test, before the full run).
- Bump the harness/JSON version string, or explain the mismatch in FINDINGS.

## P2 Minor Notes
- **Runtime.** FINDINGS says "116.0 min"; `total_elapsed_s = 6937.8` gives **115.6 min**. Either correct it or label 116 as wall-clock time including setup.
- **p = 0.0002 is the bootstrap floor.** With B = 10,000, the smallest possible value is 2/(B+1). Write "p ≤ 0.0002."
- **Null (b) is arm-specific.**
  - The Haar arm's own Null (b) is 4.05%, while PRIMARY's is 2.03%. "Haar 4.05% vs 4.05%" should say "vs its own matched Null (b)."
  - PRIMARY's Null (b) sits about 2 pp below the Haar floor. The lift over Haar is roughly 30.6 pp rather than 32.66 pp, which doesn't change the PASS.
- **E7b CIs are conditional on the 3 anchor draws.** Per-pair accuracy is averaged across draws (n_obs = 2190), so draw-to-draw variance isn't propagated. Report the per-draw spread.
- **"65.0% of N900 lift."** The arithmetic is correct (12.88/19.82 = 0.6498). But it compares a 3-draw semi-supervised result against a single-draw supervised one.
- **E7b table `p_two_sided` column.** It means "vs Null (b)" on raw rows and "vs raw_Dmatched" on csls rows; for example, N128 shows 0.0006 rather than 0.0002. Split it into two columns.
- **H-E7b.2 margin.** The 5 pp "near null" margin is about the size of the N16 effect (+5.40 pp). The observed upper bound of +0.69 pp is far inside it, so the conclusion is robust regardless.
- **H-E7c.2 matrix parenthetical.** "(n = 17–18 < 30)" doesn't cover name_ALL (n = 79). That test is INCONCLUSIVE because its CI spans 0 and +0.10.
- **§2.4 examples.** All three are verified in the raw generations:
  - Pair #4: lohe produced "an opioid analgesic" on falcon, gemma and llama, against name outputs of benzodiazepine, SNRI and benzamide.
  - Pair #28: lohe produced opioid analgesic on all three models, against name's Phenothiazine on all three.
  - Pair #24: lohe produced anticonvulsant on falcon and gemma, against name's benzodiazepine.

  Label the section "illustrative, selected post-hoc," and reconcile "Llama-3.1-8B" with the `llama3_8b` key.
- **"Unseen."** It means unseen by Z and map construction only. All 79 test drugs were gated on the LLMs recalling them (≥4/5 or 5/5).
- **"Names predict nationality, not occupation."** This rests on 13.04% vs 6.96% at n = 23. It is descriptive and untested; say so.

## v1.1.1 smoke-test change: is it strictly diagnostic?
**For inference, yes.** The change is confined to `_check_prefix_invariance`, which is a startup assertion.

What changed:
- Pre-registered: batched cos ≥ 0.9999.
- The smoke test gave 0.999703 under BF16 at batch size 24.
- v1.1.1 now requires bs=1 cos ≥ 0.9999, plus batched cos ≥ 0.999. The full-run log shows bs=1 cos = 1.000000 on all 5 models.

Why it doesn't touch the inferences:
- No estimator, γ or D selection, null construction, scoring rule, Holm family or gate threshold changed.
- The smoke run isn't reused in the results.
- The 3e-4 batched drift is identical across arms within each paired design, and orders of magnitude below the reported effects.

It is still a relaxation of a pre-registered validity threshold (batched 0.9999 → 0.999) made after seeing data, so it must be logged as a prereg amendment (P1-11). Batched BF16 generation can also occasionally flip a greedy token depending on batch composition; because the design is paired, that adds noise but no bias.

## Mandatory Disclosure Checklist

| Item | Present? |
|---|---|
| Procrustes uses recipient hidden states | ✗ (P1-2) |
| PRIMARY < classcent (−6.33 pp, p = 0.0188) | ✓ (wording, P1-5) |
| H-E7c.2 FAIL / INCONCLUSIVE | ✓ |
| H-E7b.1 FAIL (N32 tie) | ✓ (attribution, P1-9) |
| E7a FAIL / INCONCLUSIVE (n = 23, val = 2) | ✓ (diagnostics omitted, P1-1) |
| ChEMBL attribution | ✓ (license file present) |
| No overclaiming on NAME_KNN_WRONG / P106 / N16 / N128 | ✗ (P1-7, P1-8) |

## Numerical Verification Table

### E7c

| FINDINGS claim | Raw source | Match |
|---|---|---|
| H-E7c.1: 34.68 vs 2.03, +32.66 [25.82, 39.24], p 0.0002 | 0.3468 / 0.0203 / 0.3266 / [0.2582, 0.3924] / 0.0002 | ✓ |
| n_recips_dir_p01 = 4 | 4 | ✓ |
| McNemar falcon / gemma / llama / mistral / qwen | 44:0 → 1.137e-13 · 40:0 → 1.819e-12 · 26:2 → 3.033e-06 · 15:1 → 5.188e-04 · 7:0 → 0.0156 | ✓ all 5 |
| qwen g4: 17.7%, 9.8e-4 | 14/79, 14:0 → 9.77e-4 | ✓ numerically (P1-3) |
| Per-LLM table, all 45 cells | per_recipient_a / per_recipient_b | ✓ |
| Nyström 34.43 vs 2.03, +32.41 | 0.3443 / 0.0203 / 0.3241 | ✓ |
| H-E7c.2 Holm | 0.0838×3 = 0.2514; max(0.2514, 0.0926×2) = 0.2514; max(0.2514, 0.2704) = 0.2704 | ✓ |
| STEMFREE / NOVEL_SCAF / NAME_KNN_WRONG rows | all match, incl. 5/5 positive | ✓ |
| NOVEL_SCAF vs name: −16.47, p 0.0766 | −0.1647 / 0.076592 | ✓ |
| quant −1.77, p 0.5389; classcent −6.33 [−11.65, −1.01], p 0.0188 | matches | ✓ |
| Null (c) 40.51, p 0.206, "tied" | **n = 78, PRIM = 0.3513, inconclusive = true** | ✗ (P1-4) |
| same-superclass Null (b) 81.0% | 0.8101 | ✓ |

### E7b

| FINDINGS claim | Raw source | Match |
|---|---|---|
| N0: −0.27 [−1.28, +0.69], p 0.5971 | matches | ✓ |
| All 9 table rows | curves_vs_null_b / icp_vs_raw_Dmatched | ✓ |
| H-E7b.1 Holm: N64 = 0.0004, N32 = 0.7837 | 0.0002×2; max(·, 0.7837) | ✓ |
| N16 / N64 / N128: ICP > Dmatched on 5/5 | all per-recipient positive | ✓ |
| 65.0% of N900 lift | 0.6498 | ✓ |

### E7a

| FINDINGS claim | Raw source | Match |
|---|---|---|
| 24 cells of §4.1 | arms_mean | ✓ |
| Holm all 1.0; 0/7 pass | min p = 0.4326, ×7 > 1 | ✓ |
| P106 vs PN1: 30.77 vs 7.69, p 0.0006, 5/5 | matches; **n = 13, inconclusive** | ✓ (flag missing, P1-8) |
| D\* = 32 on 4/5 | mistral = 64 | ✓ |
| Fallbacks 15 / 10 / 6; centroid_cov 20/23; leak meter | matches | ✓ |

### Provenance

| FINDINGS claim | Raw source | Match |
|---|---|---|
| 6 artifact SHA-256 hashes + harness `407f9ace…` | cache_sig; harness hash recomputed on disk | ✓ |
| cos_bs1 = 1.000000, id_diff/readback = 0, self-injection 5/5 | `e7_full.log` | ✓ |
| 116.0 min | 115.6 min | ≈ (P2) |
| Results JSON version | "1.1.0" | ✗ (P1-11) |

As you asked, this report is in chat only: I wrote no files, didn't edit `FINDINGS_E7.md` or the prereg, and committed nothing.


<invoke name="ExitPlanMode">
<parameter name="plan">E7 v1.1.1 post-run audit delivered in chat (VERDICT: CONDITIONAL PASS — 0 P0, 11 P1, ~10 P2). Per your choice, no files are written, FINDINGS_E7.md and PREREGISTRATION_E7.md are not edited, and nothing is committed. No further actions planned.</parameter>
</invoke>
