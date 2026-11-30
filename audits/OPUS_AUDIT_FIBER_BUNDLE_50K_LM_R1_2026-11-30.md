Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 3 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Track A (CONV-014) Round-1 Adversarial Audit: Fiber-Bundle 50K Hybrid LM (`zero_nn v0.5.0`)

**Auditor:** Claude Opus 5.5 (`claude-opus-5-5`). This round ran on Opus because Claude Fable 5.2 had hit its weekly usage limit.
**Mode:** Read-only. No repository file was edited. All Python ran with `PYTHONDONTWRITEBYTECODE=1` on the project `.venv` interpreter, and pytest ran with `-p no:cacheprovider`.

## Verdict: **CONDITIONAL PASS**: P0 = 0 · P1 = 1 · P2 = 5

- **Hygiene and numbers:** clean. I found no leakage, every number recomputed to within 5.3e-7 (well inside the float32 tolerance), and all 12 contrasts replicate exactly.
- **The one P1:** the H12 "crown" comparator is not the preregistered "exact Chen–Goodman MKN-4". A correctly specified MKN-4 is 3.5 PPL stronger, so about 38% of the reported −9.14 PPL comes from the weaker baseline. H12 still wins against the proper MKN-4, by −5.63 PPL on 20/20 chunks.

---

## Independent Verification Table

| # | Check | Method | Result |
|---|---|---|---|
| 1 | 8 results-JSON + 7 calibration-JSON SHA-256 digests | Re-hashed the files on disk | **15/15 MATCH**. The prereg hash is the same in both JSONs (`d43bc69b4c23`) |
| 2 | Timeline | File modification times and UTC stamps | prereg 07:38:15 → calibrate script 07:41:55 → **calibration 07:42:33–08:35:23** → **test run 08:36:33–08:53:28** → Findings 08:56 ✅ |
| 3 | Locked hyperparameters, results vs calibration | Dictionary equality | Identical, including `train_exact_mkn_discounts` ✅ |
| 4 | `coherence_capital.py`, `sparse_coherence_capital.py`, `procrustes_gauge.py` vs HEAD | `git diff HEAD` in the platonic-manifolds submodule | Untouched ✅. Only `__init__.py` and `pyproject.toml` are modified, plus two new untracked files |
| 5 | pytest | Full platonic-manifolds suite | **43/43 PASS** ✅ |
| 6 | `<local-home>/` path leaks in platonic-manifolds | `grep -rIl` | **0** ✅ |
| 7 | MKN discounts are train-only | Rebuilt all train 3-gram, continuation-bigram and 4-gram count-of-counts with my own code | D2, D3, D4 match **to 6 dp**. Unique counts 39,813,099 / 9,067,907 / 71,444,407 match exactly ✅ |
| 8 | `u_bar`, `U_sem`, log-unigram are train-only | Independent float64 rebuild from train unigram counts | Parity holds (row 10) ✅ |
| 9 | Causality on real test articles | Library rollout. In 5 articles I mutated a mid-article token **and every later token** | **0.0e+00 across 35,702 rows that come before the mutation**, including rows whose target is the mutated token. The first row after the mutation changed in 5/5 articles ✅ |
| 10 | Target and future leakage over the whole test split | Library float32 `B_sem` vs my own float64 causal EMA (history ≤ t only) | max \|Δ\| = **7.3e-7 over all 277,498 rows** ✅ |
| 11 | Cross-article leakage | Rolled out 4-article chunks (forward and reversed) vs each article alone | **Bit-identical** ✅ |
| 12 | Independent CPU float64 rescoring on chunk 0 (15,727 transitions, which include the first 2,048) | Own MKN-3/MKN-4 rows, own Procrustes SVD banks, own base, exact 50,257-way logsumexp | Per-chunk NLL vs JSON: sa_fb −3.0e-8 · MKN-3 +5.3e-7 · mkn3_sem_base_only +4.5e-7 · mkn3_proc_gated +1.3e-7 · mkn3_full_fb +1.8e-7 · MKN-4 −2.4e-7 · mkn4_full_fb −1.1e-7 ✅ |
| 13 | Full-split symbolic NLL | Vectorized target probability over all 277,498 transitions | MKN-3 4.599823 (JSON 4.599822), MKN-4 4.450297 (JSON 4.450297) ✅ |
| 14 | Normalization | Library float64 rows on 50 contexts (train type count 0 to 22,877, 3 unseen) and on the first 2,048 | Max error 2.2e-16 / 5.6e-16, all P > 0. Gibbs normalization error 1.1e-15 ✅ |
| 15 | 12 Wilcoxon and Holm-12 p-values | My own exact dynamic-programming signed-rank test and Holm step-down on `per_chunk_nll` | **0 mismatches** in p, p_holm, W/T/L, ΔNLL or ΔPPL ✅ |
| 16 | Findings table cells vs JSON | Parsed the tables programmatically | **215/215 match** ✅ |
| 17 | Exploratory claims in the Findings | Recomputed | +0.17 PPL, 15/0/5, p = 0.294; −1.40, 20/0/0; identity −0.13, 14/0/6, p = 0.0296; permuted −0.79, 20/0/0. All ✅ |
| 18 | Temperature confound (τ ≠ 1) | MKN-3 at τ = 1.02, 1.05 and 1.10 on chunk 0 | τ > 1 **worsens** NLL (+0.008, +0.027, +0.073). The headline gains are not a temperature effect ✅ |
| 19 | Does the semantic base act as a hidden token cache? | Self-affinity ⟨U_sem[v], W_in[v]⟩ = 0.588 vs 0.036 for random pairs. Split the gain on chunk 0 by "target already seen in this article" | Base-only gain is **larger on first occurrences** (+0.100 nats) than on repeats (+0.091). That points to topical prediction, not a repetition cache ✅ |
| 20 | Is the MKN-4 baseline a real Chen–Goodman MKN-4? | Built a correctly specified MKN-4 whose trigram level uses continuation counts (D3c = [0.814, 1.137, 1.364]) | **82.14 PPL vs the repo's 85.65** ❌ → P1-1 |
| 21 | Does H3 isolate the relaxation step? | Normalized combined query with **no** relaxation, at the relax arm's β = 10.5 | 513.14 PPL vs sa_fb 518.43 vs relaxed 504.24 ⚠ → P2-1 |

---

## P0 findings: **none**

No leakage, normalization fault, scoring error or statistics error survived independent recomputation.

## P1 findings (1)

### P1-1: The H12 comparator is not a Chen–Goodman MKN-4, so the crown effect is overstated by about 60%
- **Where:**
  - `fiber_bundle_lm.py:366-480` and `:507-516`: the 4-gram level interpolates down to the raw-count `P3` (A3 uses raw trigram counts with D3).
  - The prereg calls this baseline "exact Chen–Goodman MKN-4" at `PREREGISTRATION…md:37`, `:51` and `:85`.
  - The Findings call H12 the "Crown 4-Gram Result" at `FINDINGS…md:62`.
- **Why it matters:** In Chen & Goodman's interpolated model, every lower order uses continuation counts N1+(• w_{i-2} w_{i-1} w_i) with its own discounts.
  - Findings line 77 does disclose the raw-count trigram level, but it still calls the model "Exact … Chen & Goodman" and never says what it costs.
  - Measured on the full test split:

    | Model | PPL |
    |---|---|
    | Correct MKN-4 | **82.14** |
    | Repo `symbolic_mkn_4gram` | 85.65 (the correct one is better on 20/0/20 chunks, p = 1.9e-6) |
    | `hybrid_mkn4_full_fiber_bundle` | 76.51 |

  - Against the correct MKN-4 the hybrid still wins: **−5.63 PPL** (ΔNLL 0.0716, 20/0/0, p_raw = 1.9e-6). So H12's *direction* holds, but 0.0419 of its 0.1135 nats (37%) is baseline weakness.
  - Line 61's claim that `hybrid_mkn3_full_fiber_bundle` "statistically ties" MKN-4 is also measured against the weak baseline. Against the correct MKN-4 it is 3.68 PPL worse overall (chunk-level 9/0/11, p = 0.52).
- **Fix (no confirmatory rerun needed):**
  1. Relabel the arm everywhere as "4-gram MKN interpolated over raw-count MKN-3 (non-standard)".
  2. Add a post-hoc reference row for the correctly specified MKN-4 at 82.14 PPL, clearly marked as post-hoc.
  3. Restate H12 as a −9.14 PPL win over the non-standard baseline, which is −5.63 PPL against a correct MKN-4.
  4. Change the "ties MKN-4" sentence to match.
  5. A clean crown claim needs a new preregistration with the hybrid built on a correct MKN-4 and calibrated on val.

## P2 findings (5)

### P2-1: H3 credits relaxation with an effect that is partly query renormalization
- **Where:** `bench…py:473-479` and `:516`; `FINDINGS…md:51`.
- **Problem:** `sa_fiber_bundle_plus_relax` also renormalizes the combined query to unit length and gives it a single new β (10.5). Neither step is relaxation.
  - Without relaxation, the normalized query at β = 10.5 already reaches 513.14 PPL. That is **−5.29 of the −14.19 PPL (about 37%)**; relaxation itself contributes about −8.90.
  - On test, β = 10.5 is roughly the best value for that no-relaxation control (9.5 → 513.70; 11.5 → 524.20), so the control is not handicapped.
- **Fix:** Say that H3 measures "renormalize + re-β + relax". Report the no-relaxation normalized arm as an exploratory control, and add a γ = 0 / steps = 0 arm to future grids.

### P2-2: Grid edges left undisclosed, or listed as interior optima
- **Where:** `calibrate…py:246`, `:355`, `:403-427`, `:435`, `:437`; `FINDINGS…md:78-87`.
- **Problem:** Findings lines 84-87 promise "Candid Grid-Edge Disclosures" but omit these edges:
  - (a) `hybrid_mkn3_full_fb_beta_base = 4.0` sits at the **bottom** of [4..8]. This is a primary arm, so the full model may be under-tuned, which works against H8.
  - (b) `sa_fb_uncentered_beta_base = 0.5` sits at the **bottom** of [0.5..4.5].
  - (c) In ValSub sweep 1, the probe β = 3.0 was the bottom edge of [3, 5, 7, 9] for **all 30** (λ, a) cells. The λ/SIF choice was therefore made at a pinned β.
  - (d) `diag_mkn3_tempered_tau = 1.0` is the **top** edge of [0.82..1.00], yet lines 78-82 list it under "Interior Optima Verified". I checked τ > 1 (row 18) and it hurts, so the effect is harmless, but the label is wrong.
  - (e) The relaxation β was locked on the first 60k val transitions only. The comment at calibrate line 403 says it would be verified on full val, and that never happens. The section header still says "Full `val`".
- **Fix:** Add (a)–(e) to the disclosure list, move τ out of the "interior" list, and correct the calibrate line 403 comment or the Findings wording.

### P2-3: The causality gate as executed is much narrower than claimed
- **Where:** `bench…py:380-395` checks only **5 rows** (the run log says "first 5 steps"). `test_fiber_bundle_lm.py:50-57` checks only `b_t`. Prereg Gate 3 (`PREREG…md:93`) requires `b_t`, `f_t` **and** the predicted distribution to be checked. `FINDINGS…md:151` does not say how small the check was.
- **Status:** I closed this independently (rows 9–11). There is no leakage, so this is a documentation and test gap only.
- **Fix:** Disclose "5 rows" in the Findings. Extend the unit test to mutate the whole suffix and assert bitwise equality of `f_t` and the full hybrid log-probability row.

### P2-4: "Untouched first-look test" and "cryptographic preregistration lock" overstate the evidence
- **Where:** `FINDINGS…md:27`, `:32`; `PREREG…md:30`.
- **Problem:**
  - The test split was already scored in CONV-013. The prereg quotes test numbers from it: 107.86 PPL and the 277,498 transition count.
  - The prereg SHA-256 is recorded by the run itself, and the prereg and every artifact are untracked in git, so there is no external timestamp.
  - Internal consistency is good: the calibration recorded the same prereg hash at 08:35:23 UTC, before the test run started.
- **Fix:** Replace the wording with "first evaluation of these arms on a test split previously used in CONV-013". Describe the lock as "SHA-256 recorded in the calibration receipt before the test run". Commit the prereg before future runs.

### P2-5: H2's mechanism claim is not measured, and its comparator is effectively "no base"
- **Where:** `FINDINGS…md:50`.
- **Problem:**
  - "Eliminates spherical background collapse" is never measured.
  - The uncentered arm's base β hit its 0.5 floor, and the arm scores 616.59 PPL, about the same as the fiber-only arm at 614.41. So H2 effectively tests "centered base vs nearly no base", not "centered vs uncentered at comparable strength".
- **Fix:** Soften the claim to "the centered base helps; the uncentered base is not useful at any β ≥ 0.5". Add a diagnostic such as the mean cosine of b_t to u_bar if the collapse claim is kept.

---

## Notes (not counted as findings)
- **MKN-4 gate:** the MKN-4 hybrid uses γ₄ as its gate, so the gate is 1 for 4-gram contexts never seen in train, whereas MKN-3 uses γ₃. This is a defensible design choice; the Findings could state it.
- **MKN-3 lowest order:** uses ε = 1e-3 additive continuation smoothing rather than interpolation with a uniform distribution. The effect is negligible.
- **"98.1%" base share:** computed in PPL. In NLL the base-only share is 0.1446 / 0.1481 = **97.6%**. Either figure is fine if labelled.
- **H8 (−0.26 PPL), H10/H11 (−0.14/−0.16 PPL, 14/0/6):** described proportionately as "modest" and "small". The missing MKN-4 sem-base-only arm is disclosed at line 87. Given H8, H12's gain is almost certainly base-driven.
- **Existing stub:** the stub `OPUS_AUDIT_FIBER_BUNDLE_50K_LM_R1_2026-11-30.md` on disk contains only usage-limit error text. I left it untouched; this report is the actual Round-1 output.

A short summary is saved to the plan file at `~/.claude/plans/you-are-performing-round-optimized-metcalfe-of-40d63826-071d-48eb-a7ca-989dce367b28.md`.
