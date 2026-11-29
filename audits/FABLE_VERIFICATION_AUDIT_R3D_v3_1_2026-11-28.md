Round 2 verification complete. Report written to the plan file; here it is.

# Round 2 Verification Audit — `R3D v3.1` Post-Remediation

**Reviewer:** Claude Fable 5.2 · **Date:** 2026-11-28
**Scope:** `experiments/r3d_v3_kabsch_bioisostere/` @ prereg `c095e1c2…56f4`, re-audited against R1 (P0=1, P1=6, P2=14)

**Counts remaining: P0 = 0 · P1 = 2 (both new) · P2 = 7 (all new) — Verdict: NEEDS REVISION (narrow)**

All 21 Round-1 findings are resolved and independently reproduced from disk. The two P1s are claim-scope defects *inside the remediation*, fixable with ~2 paragraphs from data already in the JSON.

---

## 0. Independent verification performed

| Check | Result |
|---|---|
| 15 SHA-256 digests in §5 vs disk (incl. cross-repo `.lean` + log) | **15/15 match** |
| 16 `hash_checks` re-derived | **16/16 true**, `all_hashes_match = True` |
| `.lean` blob at `foundation` HEAD `749cb4487` | tracked, blob `f331f9c3`, SHA `ec6a009c…` = log = manifest; tree clean |
| `finalize_r3d_v3_report.py` re-run in read-only symlink sandbox | **exit 0**; `FINDINGS_R3D_v3.md` **byte-identical** (`44011b6d…`), summary JSON **byte-identical** (`dd25bf88…`); repo untouched |
| Deposited-`.npz` PSD audit recomputed (28 `eigvalsh`, FP64) | **28/28 bit-identical**; **11/11 strict-PSD PASS `≥ -1e-9` on both cohorts** |
| Train-fold repeat-0 audit (5 folds × 4 matrices, train-only fits) | **8/8 bit-identical**; both cohorts PASS |
| Holm-7 / Holm-32 step-down | **7/7 and 32/32 exact** |
| `p = round((1+n_ge)/(n_perm+1), 6)` | **39/39 exact** |
| PASS rule; `n_pass`, `n_sig` | **39/39 exact**; 2 and 8 ✓ |
| 6 frozen Cohort B arms re-run from scratch (own splits) | **< 0.001 pp** |
| Audit's re-run of all 4 V3-H7 arms vs frozen bench | **0.0000 pp** |
| 19 hand-typed literals in the generator traced to code/JSON | all correct except P1-R2-2 / P2-4 |

---

## 1. P0 — none remaining

**P0-1 · RESOLVED.** The first fix branch was taken in full: file committed at `main @ 749cb4487` (clean tree, blob and content SHA matching log *and* manifest); log grown 354 B → 6,049 B carrying `COMMIT_MATCH: True`, `Build completed successfully (8927 jobs)`, `PROGRAM CHECK PASS: … 2218 Lean nodes`, a clean declaration-map check, and `Public headline theorems found: 41`. I counted **exactly 41 top-level `theorem`s** in the file (34 `private` lemmas excluded) and matched them 1:1 against the 41 axiom blocks — all `[propext, Classical.choice, Quot.sound]`, no `sorry`/`admit`/`axiom`/`native_decide`. Both files are in the manifest; §5 discloses the cross-repo location, the "right after the benchmark finished" timeline, and the abstract-theorem-vs-discrete-implementation scope.

## 2. P1 — all six resolved; 2 new

**R1 P1-1 RESOLVED.** §2 states the in-memory MPS FP32 values **failed** `-1e-9` (`strict_psd_fp64_tol_pass = False`), were checked at `-1e-6`, and the table now carries a dedicated **pre-serialization in-memory `min_eig`** column beside the deposited values and the prereg verdict. Recomputed and confirmed (`-4.316e-09 … -3.964e-08`; minor audit `+1.134e-09 … +1.553e-09`). Summary JSON records `in_memory_mps_fp32_cohort_b_prereg_m1e9_pass: false`. The hardcoded failure label is gone — `_status()` renders `**FAIL**` for any strict kernel that misses.

**R1 P1-2 RESOLVED — and I reproduced it.** All 14 kernels recomputed from the deposited `.npz`: Cohort A **11/11** strict pass (worst `+3.609e-04`), Cohort B **11/11** (worst `-9.306e-11`), zero JSON mismatches, `npz_sha256` matching disk. Indefinite arms tabulated with true eigenvalues (`K_Darboux_Field_Max` 310/161 negatives; `K_R3D_v3_full` 21/5). Train-fold refits now use train-only z-scores *and* bandwidths — all 8 values reproduced exactly (A `+8.667e-03`, B `-1.646e-15`), scoped honestly to repeat 0.

**R1 P1-3 RESOLVED in design** (see P1-R2-1). The ablation filters the *same* frame checkpoint to `tau == -1` through the *same* kernel builder — conformers/charges/weights provably fixed (verified `0.25/0.30/0.45` at `r3d_v3_physics.py:648/879/906`, v2's `0.30/0.30/0.40` at `r3d_v2_physics.py:646`), and it reproduces 5 frozen arms exactly. V3-H1 is labelled **composite**, decomposed (`+2.72 pp` inertial-vs-ROCS, `p = 0.0064`; local triangles only `+1.35 pp`, `p = 0.0802`, declared non-significant), with the mechanism moved onto Cohort B's `+2.80 pp` and the fixed-frame `+10.32 pp`.

**R1 P1-4 RESOLVED.** All three floors named and verified in the inherited source (`safe_lam = np.where(lam > 0.05, lam, 0.05)`, `np.power(np.maximum(lam, 1e-6), 0.5)`, leading eigenvector dropped). Quantified: `74.9/192` clamped, `307` negatives, `22.4` in top-192. The sweep runs **against the authors' interest** — `0.05 → 0.01 → 0.001` *raises* accuracy (`43.02 → 43.88 → 43.93`), so the preregistered floor cost ~0.9 pp rather than inflating V3-H7. `K_R3D_v3_full`'s indefiniteness now audited.

**R1 P1-5 RESOLVED.** `350/200` hits the cap in **every** fold; `1000/500` converges the train phase (`648.8/1000`, `max_step 0.00029 → 0.00010`, `n_isolated_zeroed = 0`) and moves accuracy `-0.09 pp` with `PR_train` pinned at `28.77` vs `28.81`. The strictly-PSD replication is the best addition: `+7.13 pp`, `CI [+4.41, +10.23]`, `p ≤ 1e-4`.

**R1 P1-6 RESOLVED.** "strictly $C^\infty$" is **retracted by name**; all four cutoffs verified in code (`area < 0.75`, `d ∉ [1,16]`, `height 0.25`, `M_tri = 8`). New `V3-T9` renumbering gate: `3.33e-16` / `4.44e-16` / `1.42e-14` / `8.53e-14`, `0/20` frame-count changes. Inherited `n_f > 28` cap disclosed with counts I recomputed from the 2D pickles (`69/1,011`, `72/597`, worst `Carbenoxolone` `d_ens = 264.69`; `r3d_v2_physics.py:316` confirms `[:28]` in raw order). `Fosfomycin` named as the one chiral molecule zeroed (605 flags vs 606 zero spectra).

### 🔴 P1-R2-1 (new) · The ablation's adverse arm is computed, stored, and omitted — and it contradicts the §1 headline's generality

| de-confounded contrast (frames/weights/conformers fixed) | Cohort A | Cohort B | in FINDINGS? |
|---|---|---|:---:|
| `Darboux_Max_vs_Inertial_Only_Max_v3` | +1.35 pp (p=0.080) | **+2.80 pp** (p=0.012) | ✅ |
| `Darboux_Max_vs_Darboux_PSD` | +1.51 pp | **+10.32 pp** (p≤1e-4) | ✅ |
| **`Darboux_PSD_vs_Inertial_Only_PSD_v3`** | **−0.99 pp** | **−5.26 pp**, CI **[−9.95, −0.97]** | ❌ **0 occurrences** |

`Inertial_Only_PSD` and `Darboux_PSD_vs_Inertial` appear **zero** times in FINDINGS; `finalize_r3d_v3_report.py` never reads those keys. The arm itself (A `18.22%` — second-best in the ablation; B `21.79%`) is also unreported. §1 claims local Darboux "beats … matched inertial-only"; §4.5(1) says "**cleanly** beats". The dropped arm shows the benefit is **max-aggregation-specific**: the identical frame change is *harmful* under PSD sum-convolution, on Cohort B by 5.26 pp with a cluster CI excluding zero. The honest statement is an interaction — which actually *strengthens* the PSD–localization thesis. It is also inconsistent with the report's own standard, which tabulates both adverse `2D > 3D` contrasts twice. **Fix: add the row, soften "cleanly". No new computation.**

### 🔴 P1-R2-2 (new) · "2-round Claude Fable 5.2 audit `PASS` with `0 P0, 0 P1`" has no artifact on disk

Hardcoded prose at `finalize_r3d_v3_report.py:426`. Searching both repos and `~/.claude/plans` for any Lean-audit artifact returns **nothing**; the only non-`.lean` mention is `generated/living_mind_inventory.json`, which records `"ledger_record_ids": []` — registry-tracked, no ledger record. Not in the manifest, no intake-gate evidence. Same pattern P0-1 named, far smaller scope: the mathematics *is* machine-checked by the deposited build + 41/41 axiom output, which carries the weight. **Fix: deposit and manifest the audit, or delete the clause.**

## 3. P2 — all fourteen addressed; 7 new minor

**R1 P2-1…14 closed.** Spot-verified: V3-T3 runs tryptophan (`verify_r3d_v3_gates.py:189`) with `L/L = 1.0`, `L/D = 0.777424…`, `4pt_cos = -1.0` exactly as printed; class coverage now printed for all four tiers incl. adverse **Tier 3 `12/20` test, `18/20` train**; `n_eff = 72.05 / 60.48` with max-cluster and top-5 weights; `163/597` reuse, `_cbal_by_arm` stripping, cap/single-conformer fractions, `maxMatches=32`+`except → 1.0`, one-seed `numConfs=16`, the 5 all-zero molecules, the `max_confs_darboux = 2` vs `mean 5.165` ambiguity, `is_achiral_or_racemate` breadth, and three comment inaccuracies — all disclosed. 97-drug steroid cluster re-verified independently: **cluster 26, n = 97**, CHEMBL2034 64 / CHEMBL1871 17 / CHEMBL206 9 / CHEMBL1994 7.

New: **(1)** `V3-T9`'s own flag `exact_perm_invariant_1e11 = false` is never printed while §1 pairs "…+ post-audit `V3-T9`" with "`8/8 ALL PASS`" and §6 titles it a "Gate" — the prose *is* explicit about `P3` sensitivity, but headings mislead. **(2)** The Lohe extended-budget result is **5 of 20 repeats** (`bal_acc_mean_r0_4`), quoted with no CI, p-value, or subset disclosure. **(3)** "Full convergence" cites train only; `query_steps = 497.64/500` still saturates its cap in nearly every fold (conclusion survives, wording doesn't). **(4)** `+8.12 pp` in §1 is an **untested** difference of means — no `strict_PSD_nys_fl001_vs_lohe_350` contrast exists, so that endpoint alone has no CI/p. **(5)** Prereg/code-header "Strictly Lean-4-Certified Mercer PSD" / "100% Lean-4-certified" attach certification to the *discrete Python kernels*; §6 retracts `C^∞` by name but gives these no equivalent retraction (strings are hash-locked; a §6 line is the available remedy). **(6)** `n_eff` computed for Cohort B and Tier 1 only — Tier 2/3 get none, so the new Tier-3 coverage gap sits without inferential-weight context. **(7)** `2/7`, `5/7`, `11/11` are string literals, not interpolations (`:219/:226`) — currently correct, but drift-prone, the class R1 P2-2 was about.

## 4. What I attacked and could not break

- **The remediation moved no pre-audit number.** FINDINGS regenerates **byte-for-byte** from the frozen JSONs, so the 184-row leaderboard and all 39 contrasts are a pure function of artifacts pinned by SHA-256 in three independent places. No post-hoc edit survives a hash check.
- **No hash/leakage/inference/zero-NN regression.** 15/15, 16/16, Holm exact, permutation-`p` identity exact on 39/39, `n_pass = 2`, `n_sig = 8`, `max OOF ECFP4 = 0.3951/0.3980/0.3980/0.3951` across all 20 repeats.
- **Both PASSes independently reproduce.** The audit's Nyström re-implementation hits all four V3-H7 arms at `0.0000 pp`; my from-scratch re-run of six Cohort B arms lands within `0.001 pp`. V3-H7 replicates on a 100% strictly PSD kernel.
- **The Lean companion is real and non-vacuous.** 41 theorems, 41 axiom reports, three standard axioms, zero `sorry`, tracked at the named commit, 2,218 registry nodes.
- **Candor improved where it was weakest.** V3-H1 labelled composite with its non-significant component stated; the preregistered floor shown to have *cost* accuracy; Lohe given 3× budget and still losing; `2/7` leading the summary; `C^∞` retracted outright.

## 5. Verdict

### **NEEDS REVISION** — P0 = 0 · P1 = 2 · P2 = 7

Round-1 remediation is **complete and verified**, and I reproduced the load-bearing evidence rather than accepting it: 28/28 eigen-audits bit-identical, 8/8 train-fold values bit-identical, FINDINGS byte-identical on regeneration, 10 frozen arms independently re-run.

Blocking items are both document-only: report the `Darboux_PSD_vs_Inertial_Only_PSD_v3` arm and reframe §1/§4.5(1) as an interaction; and either deposit or drop the Lean "0 P0, 0 P1" clause. Not a FAIL and not near one — no leakage, no fabricated or drifted number, no broken hash, no invalid inference, zero-NN contract intact. With those two paragraphs fixed this is a publishable negative result with two clean methodological positives.

---

Two notes on process: I ran `finalize_r3d_v3_report.py` in a `/tmp/r2_finalize` symlink sandbox (inputs symlinked, script copied so `__file__.resolve()` points at the sandbox) rather than in place, so the repo's `FINDINGS_R3D_v3.md` and summary JSON were never rewritten — mtimes are still 21:06. Scratch scripts and logs are in `/tmp/r2_verify/` if you want to re-run them. And `FABLE_VERIFICATION_AUDIT_R3D_v3_1_2026-11-28.md` is still 0 bytes because plan mode blocks writing it; say the word and I'll install this report there.
