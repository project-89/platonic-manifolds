# Referee Report — `R3D v3` Adversarial Audit

**Reviewer:** Claude Fable 5.2 (adversarial statistical / cheminformatics / scientific-software referee)
**Scope:** `experiments/r3d_v3_kabsch_bioisostere/` @ prereg SHA-256 `c095e1c2…56f4`
**Counts: P0 = 1 · P1 = 6 · P2 = 14 — Verdict: NEEDS REVISION**

*(Plan mode is active, so I could not write to the 0-byte `FABLE_ADVERSARIAL_AUDIT_R3D_v3_2026-11-28.md`. The full report is persisted at `~/.claude/plans/you-are-an-adversarial-mossy-puppy-of-e0c08839….md`; say the word and I'll install it into the experiment directory.)*

---

## 0. Independent verification performed

Every number below was recomputed from disk with `shasum`/`python3 -I`, not read from prose.

| Check | Result |
|---|---|
| 11 SHA-256 digests in FINDINGS §5 | **all 11 match**; `hash_checks` all-true confirmed |
| Code hashes in gates / provenance / bench JSONs | **all match disk** |
| **Every tabulated FINDINGS number** — 7 confirmatory + 32 exploratory + 12 PSD + 184 leaderboard rows regenerated from raw JSON with the exact format strings | **235/235 byte-exact, 0 mismatches** |
| Holm-7 / Holm-32 re-derived step-down | **7/7 and 32/32 exact** |
| `p = (1 + n_perm_ge)/(n_perm + 1)` | **7/7 exact** |
| PASS rule `Δ>0 ∧ CI_lo>0 ∧ p_holm<0.05`; `n_pass`, `n_sig` | **7/7 exact**; 2 and 8 ✓ |
| PSD spectra, both cohorts, 8 kernels + refused fusion | see P1-1 / P1-2 |
| Cohort B metadata, cluster sizes, ensemble diagnostics | **all match exactly** |
| Zero-NN scan across `r3d_v3_*` + 4 imported engines | **clean** |
| Lean-4 companion | see P0-1 |

---

## 1. P0 — Fatal (1)

### P0-1 · "Lean-4-certified" asserted as fact with zero verification evidence; the named companion is absent from this repository and post-dates the benchmark

Claimed unconditionally in four places: prereg frontmatter `formal_lean_companion:`, prereg:37 "**Strictly Lean-4-Certified Mercer PSD**", prereg:44 "*(100% Lean-4-certified strictly PSD)*", and `r3d_v3_physics.py:12` / `bench_r3d_v3.py:22`.

What is on disk:

1. **The named file does not exist in this repository.** `find . -iname "*DarbouxEnsemble*"` returns nothing; `Foundation/Rung2_Matter_3D/` exists in five sibling worktrees and contains no such file.
2. It exists only in a **different repo** — `…/project89/coherence-lattice/foundation/Foundation/Rung2_Matter_3D/DarbouxEnsembleGeometry.lean`, 153,728 B, **mtime 20:39** — 7 min after the benchmark finished, 5 min after FINDINGS was generated, 83 min after the "hash-locked" prereg. A companion written afterward cannot have certified the kernel "paired with" it.
3. **The sole verification artifact is an empty build.** `lean4_darboux_ensemble_verification.txt` (354 B) contains a commit SHA, a file SHA-256, and the header `=== lake build Foundation … ===` **followed by nothing** — no `Build completed successfully`, no job count, no `Lean nodes`, no `PROGRAM CHECK PASS`. Those are exactly the four strings `finalize_r3d_v3_report.py:96–100` greps for.
4. Neither file is in the hash manifest, so neither is covered by `all_hashes_match = True`.

A `PROVED`-class claim with no intake-gate evidence, which `AGENT.md` §2/§5 forbids outright.

**Mitigating, and it matters:** the mathematics is fine and I verified it independently (§4) — the certification *claim* is the defect, not the PSD property. FINDINGS §5 and `verification_log_present: false` honestly report the log as absent.

**Taxonomy note:** this maps to the brief's "fabricated" category rather than leakage/hash/inference. Read P0 strictly as the five enumerated items and it re-grades to P1-critical; it blocks publication either way.

**Fix:** land the Lean file here, run `lake build`, capture a non-empty log, add both to the manifest, re-run finalize — *or* delete every "Lean-4-certified" string and restate the property as analytically proven + numerically verified (which it is).

---

## 2. P1 — Major (6)

### P1-1 · Preregistered PSD tolerance silently substituted (−1e-9 → −1e-6); Cohort B channels labelled PASS while printing violating values

Prereg:65 specifies `min_eig ≥ -1e-9`; §3 says "`8/8` ALL PASS Required". `compute_r3d_v3_cohorts.py:286` uses `tol = -1e-6` for the four FP32/MPS channels. All four Cohort B values land between the thresholds:

| channel | Cohort B `min_eig` | vs prereg −1e-9 | reported |
|---|---:|:---:|:---:|
| `K_Darboux_Shape_PSD` | −1.164e-08 | **FAIL** | PASS |
| `K_Darboux_ESP_PSD` | −3.964e-08 | **FAIL** | PASS |
| `K_Darboux_Color_PSD` | −4.316e-09 | **FAIL** | PASS |
| `K_Darboux_Field_PSD` | −1.673e-08 | **FAIL** | PASS |

Provenance honestly records `"strict_psd_fp64_tol_pass": false` for all four; `finalize_r3d_v3_report.py:220–221` reads only `strict_psd_pass` and **discards the strict field**, so FINDINGS §2 prints a bare "PASS" next to a number that fails the preregistered bound, with no mention of the substitution. Compounding: `verify_r3d_v3_gates.py`'s V3-T4 is a **6×6 probe** on three kernels and never tests `K_R3D_v3_strict_PSD` — the gate carrying the "8/8" headline does not implement its own spec.

### P1-2 · The audited matrices are not the benchmarked matrices — Cohort B's PSD numbers are irreproducible from the published artifacts

Audit runs on in-memory FP64; `.npz` persists FP32; the bench consumes FP32 upcast:

| channel (Cohort B) | FINDINGS §2 | recomputed from `.npz` | ratio |
|---|---:|---:|---:|
| `K_Darboux_Shape_PSD` | −1.164e-08 | **−4.597e-11** | 253× |
| `K_Darboux_ESP_PSD` | −3.964e-08 | **−9.306e-11** | 426× |
| `K_Darboux_Color_PSD` | −4.316e-09 | **−1.978e-11** | 218× |
| `K_Darboux_Field_PSD` | −1.673e-08 | **−2.919e-11** | 573× |
| `K_R3D_v3_strict_PSD_full` | −1.251e-10 | **+9.579e-17** | sign flip |

Both directions are worth stating: the substantive PSD claim is **sound** — on the deposited artifacts 0 eigenvalues fall below −1e-9 on all four channels on both cohorts, so the *preregistered* criterion actually passes. But **none of Cohort B's five published PSD numbers can be reproduced from the deposited files**, defeating the point of a cryptographically provenanced audit. (Cohort A reproduces to 5–6 s.f.) Separately, `K_4pt_chiral_RBF` and `K_R3D_v3_strict_PSD_full` are audited with **full-cohort** z-scores/bandwidths while the bench uses **train-fold-only** ones — not leakage (those kernels never leave the audit) but the audit certifies a different object than the one evaluated.

### P1-3 · V3-H1 — the only substantive PASS — is confounded across ≥4 changes; its mechanism claim is not isolated

`K_Darboux_Field_Max` maximizes over `{local triangle poses}` **∪** `{the same 4 proper inertial flips v2 uses}` (`r3d_v3_physics.py:642`, `879`) — its pose set **strictly contains** v2's, so part of "Darboux beats inertial" is structural. The contrast simultaneously changes (1) pose family, (2) channel weights `0.25/0.30/0.45` vs v2's `0.30/0.30/0.40`, (3) conformers (top-≤2 Boltzmann, pH 7.4, MMFF94s ε = 78.4 vs single vacuum), (4) charge model. No ablation isolates any of them, yet §4.5(1) concludes *"Receptor recognition depends on the single best-aligned bioactive pose"*.

**The clean evidence already exists:** `EXP_darboux_max_gt_darboux_psd_cohort_b` (+10.32 pp, `p_holm_exp ≤ 0.0032`) holds frames/weights/conformers fixed and varies only max-vs-sum-convolution. That contrast is sound; H1 is not — move the mechanism claim onto it.

### P1-4 · The preregistered "Diffusion Nyström (D = 192, t = 0.5)" hides regularization that is load-bearing for V3-H7

`inductive_nystrom_sym_loo` drops the leading eigenvector, **hard-floors the Nyström denominators** at `max(λ, 0.05)`, and floors diffusion weights at `max(λ, 1e-6)^0.5`. With `n_train ≈ 478` and `D = 192` the retained block spans eigenvalues ranked 2…193 of 478 — the 0.05 floor is active across much of the embedding, and it silently clamps the **negative** eigenvalues that necessarily arise because the fused kernel contains the indefinite `K_Darboux_Field_Max` (Cohort B `min_eig = −1.557`, **161 eigenvalues < −1e-9**). None of this is preregistered. Relatedly, `R3D_v3_full` is itself not PSD (0.20 · `K_Darboux_Field_Max`) and is never audited.

### P1-5 · V3-H7's mechanistic attribution discards the diagnostics that would discriminate rank saturation from non-convergence

`inductive_lohe_ncm_sym_loo` returns `train_steps`, `train_max_step`, `query_steps`, `query_max_step`, `n_isolated_zeroed`; `bench_r3d_v3.py:435` logs **only `PR_train`** — then §4.5(4) concludes the gap *"confirm[s] Nematic Lohe's effective-rank saturation"*. The dismissed arm is a 350/200-step projected-gradient solver from random init (`seed = 42 + 17r`) versus a deterministic eigendecomposition, with no convergence evidence retained and no γ/D/step sensitivity. A 7.08 pp deficit is at least as consistent with under-convergence. *(I checked and cleared the leakage concern: row i depends only on `att_all[i]`, `Z_all[i]`, and train-only `C_tr`/`m_tr` — Lohe is strictly inductive despite V3-T7 gating only Nyström.)*

### P1-6 · Two advertised exact invariances are overstated and neither is gated

**(a) "strictly `C^∞`"** (prereg:35) is false: hard top-`M_tri = 8` truncation of a list sorted on *rounded* keys, plus hard cutoffs `area ≥ 0.75 Å²`, `1.0 ≤ d ≤ 16.0 Å`, `min_height ≥ 0.25 Å`; the 4-point spectrum additionally **discards** every quartet whose four `(type, round(Σd,4))` keys aren't distinct (`:341`). All discontinuous in the coordinates.
**(b) "atom-order-invariant"** is not guaranteed and **never tested** — on priority ties `cand_tris.sort` falls back to stable enumeration = atom-index order; no gate in V3-T1…T8 permutes atom order. Empirical corroboration: Cohort A has **606** exactly-zero chiral spectra but only **605** achiral flags — one genuinely chiral molecule is zeroed by the key-degeneracy filter.

---

## 3. P2 — Minor (14)

1. **V3-T3 molecule drift three ways:** prereg and gate docstring say "L/D-**alanine**", an inline comment says "**Ibuprofen**", the code runs **tryptophan** (stronger than preregistered — only the docs are wrong).
2. **Hardcoded failure label:** any `strict_psd_pass == False` renders as the literal `'indefinite (expected for Max)'` — a future failure in `K_R3D_v3_strict_PSD_full` would be mislabelled as expected.
3. **Split class-coverage computed then never reported.** Recomputed: Cohort B **28/28 test and train** (prereg claim ✓); Tier 1 26/27 test, 27/27 train; Tier 2 25/29, 28/29; **Tier 3 12/20 test, 18/20 train** — Tier-3 train folds missing 2 of 20 classes make those structurally unpredictable.
4. **Effective sample size unreported:** 287 clusters headline, but `n_eff = 1/Σw² = 72.1`; largest cluster 8.55%, top-5 19.0% of inferential weight. (§4.5(3)'s "97-drug steroid cluster" verified: cluster 26, n = 97 — glucocorticoid 64 / androgen 17 / estrogen 9 / mineralocorticoid 7.)
5. **Prereg promise of fresh v1.1 spectra on "ALL 597" not kept:** **163/597 (27.3%)** reuse Cohort A's cache. Verified inconsequential (identical SMILES, seeded engine, FP32 storage idempotent) — but the split is stdout-only, in no artifact.
6. **Inference inputs not persisted:** `_cbal_by_arm` / `_cluster_bal_w` are stripped by `_clean()`; no CI or p-value is re-derivable without re-running the full 20×5 benchmark.
7. **Ensembles sampling-truncated, not energy-truncated:** 34%/37% hit the `max_keep = 8` cap; **10.8%/7.4% retain a single conformer**, for which `P3D_3D_ens ≡ P3D_3D_single` and `flex` carries nothing — mechanically diluting V3-H2. Unreported.
8. **RMSD de-dup biased toward duplicates:** `maxMatches=32` can miss symmetry-optimal mappings (over-estimating RMSD → under-pruning), and `except Exception: rmsd = 1.0` treats failures as distinct. No counter.
9. Prereg says "16 uniform ETKDGv3 **seeds**"; code uses **one** seed with `numConfs=16`.
10. **Degenerate all-zero block:** 5 Cohort A molecules have all-zero spectra; `ruzicka_kernel` returns `1.0` for two zero vectors, creating a mutual-similarity-1.0 5×5 block in four kernels. Matched across 2D/3D so contrasts stay fair; no gate detects it.
11. Darboux channels see only **2** conformers (`max_confs_darboux = 2`, correctly preregistered), yet §2 prints "mean conformers kept = 5.165" beside the frame counts.
12. **Dead/misleading code:** `unassigned_centers` computed and unused (`:273`); "Canonical sign disambiguation via skewness" (`:409`) describes code that doesn't exist; the chunk-skip comment claims "**exactly**" for a 1e-12 truncation.
13. `is_achiral_or_racemate = (len(assigned_centers) == 0)` zeroes *all* undefined-stereo molecules, broader than the preregistered "**single-center** racemates".
14. "Zero learned weights" is loose — `FUSE_INNER_CV_*` selects two weights from training labels (train-only, exploratory, so not leakage). Also a 0-byte audit placeholder ships in the tree.

---

## 4. What I attacked and could not break

**No data leakage on any traced path.** `kernel_2d_e7c_train_only` and both `rbf_kernel_train_only*` fit z-scores *and* bandwidths on train rows only. **`P3D_2D_topo_cal` is clean** — `scale_alpha = median(median_ratios[tr])`, train indices only, labels never touched, both blocks recomputed with that single α (`cal_alpha_mean` 0.7265/0.7314/0.728/0.7213 tracks the global medians 0.7274/0.7312, as an unbiased fold statistic should). Precomputed global kernels are leakage-free *by construction*: Ruzicka is parameter-free and pairwise; Darboux channels are cosine-normalized by each molecule's own self-overlap, so `K(A,B)` depends only on A and B (verified: exact symmetry, exact unit diagonals). The full-cohort `full_rbf_unit_diag` / `full_2d_e7c_unit_diag` never reach `.npz` or the bench. `build_sym_loo_blocks` normalizes test rows with train degrees + own row degree; both embeddings are inductively isolated. Splits hard-`assert` zero cluster overlap and `max cross-fold ECFP4 < 0.40` on all 100 fold-pairs × 20 repeats plus 20 distinct partitions; cohort construction unions on ECFP4 ≥ 0.40 ∨ InChIKey-14 ∨ shared multi-ring Murcko scaffold, so `0.3951 < 0.40` holds by construction (recomputed).

**No fabricated or mismatched numbers.** 235/235 tabulated values regenerate byte-exactly; all 11 digests verify; every provenance diagnostic reproduces from `.npz`.

**Inference is valid as implemented.** `holm_bonferroni` is textbook step-down with correct `m` and monotone enforcement. The sign-flip test is a legitimate weighted cluster-level randomization test — `obs_diff ≡ Σ_c w_c · mean_r(diff_rc)` is exactly the all-`+1` assignment — with the standard conservative `(1+n)/(N+1)` estimator and its floor honestly disclosed as `≤ 1.0e-4 (0/10,000)`. RNG streams genuinely separate. The two-level bootstrap widens CIs — conservative. **Comparator selection for H3/H6 takes the maximum**, which makes the one-sided test strictly harder; H6 even adds a placebo beyond the prereg list — conservative again.

**The Haussler R-convolution PSD argument is correct.** `S_χ` is a sum over frame pairs of a product of PSD kernels (type indicator ⊗ Gaussian edge kernel ⊗ L²(ℝ³) field inner product); `I_esp` is a true L² inner product of charge-weighted Gaussians; `I_color`'s weight is block-diagonal PSD since `(n·n')² = ⟨nnᵀ, n'n'ᵀ⟩`; cosine normalization and `½(1+K_esp)` preserve PSD; zero-feature isolation is a rank-1 `e_z e_zᵀ` block; Cauchy–Schwarz bounds the Tanimoto/Hodgkin terms in `[0,1]` without clipping. Accumulation bookkeeping (`np.add.at` / `np.maximum.at` + span-pair logic) adds each ordered frame pair exactly once, including for molecules straddling spans. **The chiral spectrum is exactly parity-odd** (reflection-invariant ordering keys × sign-flipping volume) — confirmed at `cos = −1.0` exactly. **Boltzmann weighting is correct** (`kept[0]` is provably the global minimum; RT = 0.61603 at 310 K; log-sum-exp; `Σw = 1` to 1.1e-16).

**Zero-NN contract upheld.** No `torch.nn`/`nn.Module`/`autograd`/`.backward()`/optimizer/fitted sklearn estimator anywhere; sklearn is metrics + splitter only, torch is a tensor backend only.

**Candor is genuinely strong where it counts.** `2/7` PASS leads the summary. Both adverse `2D > 3D` contrasts are reported with CIs and p-values in §1 *and* §4 (−4.55 pp ATC-2; −11.19 pp Cohort B at `p ≤ 1e-4`). `K_Darboux_Field_Max`'s indefiniteness is tabulated with true eigenvalues. All five FAILs are tabulated. §4.5(3) concedes the preregistered arm is beaten by the *non*-preregistered `FUSE_PURE_SCHUR_2D_x_R3D_v1_plusQ` (44.69% vs 43.05%) and diagnoses its own weights as the cause. §5 records the Lean log as absent rather than claiming a build.

---

## 5. Scientific bottom line

- **3D fields do not beat matched 2D topology.** H2, H3, H4 all FAIL; standalone `R3D_v3_full` *loses* to `2D_E7c` by 4.55 pp (ATC-2) and 11.19 pp (Cohort B, `p ≤ 1e-4`). The report says so.
- **Neither PASS supports the headline thesis.** H1 is confounded (P1-3); H7 is two embedding algorithms on the same kernel, resting on undocumented floors (P1-4/P1-5).
- **The one clean positive is methodological:** best-pose `max` beats PSD sum-convolution within an identical frame set (+10.32 pp). That says the Mercer-PSD property the paper markets hardest *costs* accuracy — a real and interesting result.
- **The strongest arm is not the preregistered one**, which the report concedes.

A defensible paper exists here: a *negative* result on 3D molecular fields with one clean positive on pose aggregation — not the "Darboux-frame upgrade" the preregistration frames it as.

---

## 6. Verdict

### **NEEDS REVISION** — P0 = 1 · P1 = 6 · P2 = 14

**Blocking:** P0-1 (remove or substantiate every "Lean-4-certified" claim); P1-1/P1-2 (disclose the tolerance substitution; make the audited matrices the published ones). **Before any confirmatory claim is restated:** P1-3 (de-confound or reframe H1), P1-4/P1-5 (document the Nyström floors; report Lohe convergence), P1-6 (drop "strictly `C^∞`"; add an atom-permutation gate).

**Not a FAIL:** no leakage, no fabricated number, no broken hash, no invalid inference, zero-NN contract holds. On independent recomputation the statistical machinery is exactly right, and the adverse-result reporting is better than most published work in this area.
