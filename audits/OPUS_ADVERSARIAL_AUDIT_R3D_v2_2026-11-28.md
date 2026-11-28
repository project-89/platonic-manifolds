I have completed the cross-check. Writing up the report.

---

# ADVERSARIAL REFEREE REPORT — `R3D v2` (Nature Methods / NeurIPS standard)

**Reviewer:** Adversarial referee, independent re-derivation
**Artifacts audited:** 10 requested files + 4 dependency modules (`bench_r3d_v1.py`, `build_e6_v4_manifolds.py`, `r3d_v1_1_cohort_dataset.json`, `results_e7c_3d_v2_gpu.json`)
**Date:** 2026-11-28

## 0. Scope of verification — what I could and could not check

**Independently re-derived by hand and confirmed correct:** Holm‑8 (offline m=7-of-8 and final unified m=8), Holm‑5 (per‑LLM), Holm‑20 (live secondary) — all 33 adjusted p‑values, including step-down monotonicity enforcement; the 5‑LLM pooling arithmetic; the cluster-weight ↔ balanced-accuracy identity; the Gaussian product prefactors; ~120 cross-artifact numeric values.

**Could not verify in this session (no shell available):** SHA‑256 digests cannot be recomputed. I verified instead that every recorded digest is **mutually consistent across all four JSONs plus the FINDINGS front-matter** (prereg `95e53d45…` appears identically in 4 places; physics `39675c94…` in 3; `prepare_script_sha256 86338881…` matches between `results_e7c_3d_v2_gpu.json:19` and the unified `disk_sha256`, proving the bundle builder was not edited post-bundle). No evidence of digest inconsistency anywhere — the one break is the per-model eval SHA, discussed below.

**Not present in the audited tree:** `Foundation/Rung2_Matter_3D/MolecularFieldGeometry.lean` does not exist on `main` (it is on unmerged branch `feat/r3d-v2-molecular-field-lean`). Every Lean 4 claim is therefore unverifiable from this artifact set.

---

## P0 — Fatal / invalidates a reported PASS

### P0‑1. `V2-T5` reports a PASS and a "measured value" for a check that is never executed

`verify_r3d_v2_gates.py:191-199`:

```python
max_type_diff = 0          # initialised...
for cl in probe_clouds:
    assert cl["P3D_3D_matched"].shape == cl["P3D_2D_topo"].shape == (658,)
    max_fold_l1 = max(max_fold_l1, float(np.sum(np.abs(...))))
t5_pass = bool(max_type_diff == 0 and max_fold_l1 > 1.0)
```

`max_type_diff` is **never assigned**. The `max_type_diff == 0` conjunct is a tautology; no atom-type comparison is performed anywhere in the gate. Two consequences:

1. **`results_r3d_v2_gates_T1_T8.json:34-37` omits `max_type_diff` entirely** (only `max_fold_l1` is written) — the gate's own output silently lacks the field.
2. **`FINDINGS_R3D_v2.md:70` publishes "`0` atom-type mismatch" in a column headed "Measured Value."** That is a reported measurement with no computation behind it.

Second deviation in the same gate: the pre-registration (`PREREGISTRATION_R3D_v2.md:67`) requires `max |d_3D − d_topo| > 1.0 Å` — a **distance in Ångström**. The code tests the **L1 norm of the 658‑D feature-vector difference** (`max_fold_l1 = 1846.24` vs threshold `1.0`), a different quantity three orders of magnitude above a threshold calibrated for the other one. The gate cannot fail.

**Mitigating (stated for fairness, not as a defence):** atom-type identity between `P3D_3D` and `P3D_2D_topo` is *structurally exact* — `r3d_v2_physics.py:529-530` feeds the **same `pharm["fam_ids"]` array** to both encoders. No downstream number changes. But a mandatory pre-registered gate reporting PASS plus a fabricated measurement is not survivable in a methods venue. Per the stated taxonomy ("invalidates a PASS verdict"), this is P0.

---

## P1 — Substantive issues requiring revision before publication

### Statistical inference

**P1‑1. The `p` entering every live Holm family is a Bayesian-bootstrap tail mass, not a p‑value.**
`eval_e7c_3d_v2_gpu.py:345`: `p_twoway = (1 + np.sum(boots <= 0.0)) / (n_boot + 1)`. This is posterior tail mass under a Rubin bootstrap, not a frequentist p‑value under any null. It is fed to Holm‑5 (`:685`), Holm‑20, and into `V2-H8`'s slot in the unified m=8 family. Holm controls FWER only for valid p‑values.

The prereg (`§4`) specifies "two-level cluster-paired bootstrap **+** 10,000-draw sign-flip cluster permutation test" — CI from the bootstrap, **p from the permutation**. The offline path does exactly that (`bench_r3d_v1.py:160-162`); the live path does not, even though a valid sign-flip p is computed alongside (`:352-354`) and discarded for the Holm families. The discrepancies are material in the secondary battery: `FUSE_v1_vs_2D_only` is `p_twoway = 0.0350` vs `p_signflip = 0.0039` (9×); `2D_only_vs_CROSS_NULL` is `0.0026` vs `0.0003`.
*Not outcome-determinative for H8*: `p_signflip` is also `0.0001` pooled (≤ 0.0011 per model), so H8 survives the correct substitution (8 × 0.0001 = 0.0008).

**P1‑2. The "two-way donor × base" bootstrap double-weights the same clusters.**
`prepare_e7c_3d_v2_gpu_bundle.py:97-144` draws donors *and* bases from the same 189 test molecules, with `max_reuse = 1` — i.e. a **perfect 1:1 matching**, not a crossed design. `eval_e7c_3d_v2_gpu.py:337-343` then computes `np.unique(donor_clusters)` and `np.unique(base_clusters)` **separately** and assigns each cluster two *independent* `Exp(1)` weights, one per role. The same physical unit is resampled as if it were two independent units, and donor/base effects are fully aliased with the pair. The label "two-way donor×base cluster CI" overstates the variance decomposition the design can support.
*Direction of bias:* the product of two `Exp(1)` weights is over-dispersed (Var = 3 vs 1), widening the CI — **conservative**; the role-independence error cuts the other way. Net ambiguous, but H8's significance does not hinge on it: the one-way donor-cluster sign-flip permutation (`:349-354`, a valid test) independently returns `0.0001`.

**P1‑3. The offline exploratory battery receives no multiplicity adjustment at all, while the live one gets Holm‑20.**
33 contrasts are computed across the three tiers (`bench_r3d_v2.py:397-415`); 7 are confirmatory, leaving **~26 unadjusted exploratory contrasts**. The two headline exploratory claims are marginal under even modest control:
- `FUSE_SCHUR vs 2D_E7c` Tier 3: `p = 0.0017` → ×26 ≈ **0.044**
- `R3D_v2 vs R3D_v1` Tier 2 (`V2-H1` at ATC‑3): `p = 0.0013` → ×26 ≈ **0.034**

Both survive, but barely, and the adjustment is currently absent. The asymmetry (rigorous Holm‑20 live, nothing offline) must be fixed.

**P1‑4. `FINDINGS §1.4` / `§4.3.2`: "beat `2D_E7c_rawknn` across all 3 tiers" — in 2 of 3 tiers the CI covers zero.**
Tier 1: Δ = +2.18 pp, CI **[−0.40, +5.07]**, p = 0.058. Tier 2: Δ = +1.47 pp, CI **[−0.34, +3.65]**, p = 0.0449. Only Tier 3 excludes zero. The text gives the p-value for Tier 3 only and omits both CIs. This is selective emphasis on a claim that is non-significant in the flagship tier.

**P1‑5. A statistically significant *adverse* contrast is computed and then omitted from FINDINGS.**
`R3D_v2_vs_2D_E7c` (Tier 1): Δ = **−4.85 pp**, CI **[−9.38, −0.30]** (excludes zero), p = 0.9835 — i.e. the 2D graph kernel **significantly beats** the full pure‑3D kernel. The same holds at Tier 2 (Δ = −4.60 pp, CI [−8.09, −0.53]). These are in `results_r3d_v2_benchmark.json:289-298, 624-633` but appear **nowhere in the FINDINGS narrative**; they are visible only by reading two rows of the §4.1 leaderboard. Since `V2-H2` ("3D beats size+charge") is one of only two PASSes, the fact that the same 3D kernel loses significantly to 2D must sit in the same paragraph.

**P1‑6. "Monotonic 3D strengthening toward binding pockets" is an untested 3-point trend confounded with N and chance level.**
`§1.4`/`§4.3.2`: −1.31 → −0.02 → +1.11 pp. Arithmetic verified. But no individual contrast is significant (p = 0.953, 0.510, 0.220), **no trend or interaction test is performed**, and the tier ordering is simultaneously an ordering by decreasing N (1011 → 709 → 352) and increasing chance (3.70% → 3.45% → 5.00%). Presented twice as a mechanistic finding.

### Pre-registration deviations

**P1‑7. The confirmatory `V2-H8` arm is an *exploratory* kernel, selected on offline test-fold leaderboards, carrying the pre-registered arm's name.**
`prepare_e7c_3d_v2_gpu_bundle.py:217` builds `Kf_v2 = K2 * Kv2` — the **pure** Hadamard product — and `:238` names it `Z_FUSE_SCHUR_2D_x_R3D_v2_nys`. The prereg `§1.4` defines `FUSE_SCHUR_2D_x_R3D_v2` as the **inner-CV-tuned conical** fusion over a grid whose maximum is `w_s = 0.75`; pure Schur (`w_s = 1`) is outside it, and `FINDINGS §4.3.1` itself classifies pure Schur as **exploratory**. The same configuration cannot be exploratory offline and confirmatory live.

The selection basis is documented in the script's own docstring (`:9-10`): *"Uses Lean-4-certified pure Schur-product fusion (`K_2D * K_R3D_v2` = #1 on ALL three offline tiers: 31.45% ATC‑2, …)"* and `:7` *"proven +4.4 to +5.1 pp stronger than rank-capped Nematic Lohe on Tier 1."* Those leaderboards were computed on the full 1,011-molecule cohort in 20×5 CV — **including the 189 live test molecules as test-fold members** (`§5`: train 623 + val 199 + test 189 = 1,011). `FINDINGS §6.3`'s defence ("zero LLM or **test-label** exposure") is therefore too strong: the live test molecules' ATC‑2 labels did enter the offline leaderboard that drove the choice.

*Why this is P1 and not P0:* every arm beats its own cross-null — `lohe96` **+1.302**, `2D_only` +0.909, `R3D_v2_full` +0.753, `SIZE_CHARGE_NULL` +0.709, all Holm-significant. The H8 PASS is robust to the kernel and embedder choice, so the selection did not manufacture it. But the deviation and the name collision must be corrected.

**P1‑8. `V2-H3` confirmatory uses the *unmatched* 676‑D vs 658‑D contrast; the matched control is computed and never reported.**
`bench_r3d_v2.py:455` wires `V2_H3` to `P3D_3D_vs_P3D_2D_topo` (676‑D, including the 18‑D aromatic π‑orientation block that has **no 2D counterpart**). The properly matched contrast `P3D_3D_matched_vs_P3D_2D_topo` is computed at `:402` and its numbers (Tier 1 Δ = −1.28 pp p = 0.945; Tier 2 +0.10 pp p = 0.453; Tier 3 +1.08 pp p = 0.225) **appear nowhere in FINDINGS**, nor does the `P3D_3D_matched_rawknn` arm appear in the §4.1 leaderboard. The prereg `§1.2` states the control's whole purpose is to isolate 3D folding — that requires the matched arm as primary.
*Fairness note:* the matched result is nearly identical, so the H3 FAIL is unaffected. **And the negative result is stronger than reported:** the shared binning grid (bins `[2.0..14.0] Å`, triangle thresholds 4.5/8.5 Å, `d > 20 Å` skip at `r3d_v2_physics.py:118, 292, 304-305`) is calibrated for Euclidean distances, whereas through-bond path lengths are systematically longer — so `P3D_2D_topo` is *handicapped* by the matched encoder and still wins.

**P1‑9. `V2-H7` cannot test the rank hypothesis it was written to test.**
`build_e6_v4_manifolds.py:165`: `G = (Kt_tt @ Z_tr) − gamma_nem*(Z_tr @ C_tr) − …` with `gamma_nem = 10.0` fixed at both D. The nematic penalty, not D, sets the effective rank — confirmed by D=64 vs D=192 being identical to 4 decimals for **both** `R3D_v2_full` (0.2178/0.2179) and `2D_E7c` (0.2392/0.2395). `FINDINGS §1.4` states this mechanism correctly, but the decisive diagnostic was computed and thrown away: `inductive_lohe_ncm_sym_loo` returns a participation ratio `pr` (`:196-199`) which `bench_r3d_v2.py:263` discards via `Z_lohe, _ =`. The prereg's H7 conflates ambient dimension with spectral rank; the FAIL is uninformative about the rank hypothesis rather than evidence against it.

**P1‑10. Spectral `FUSE` arms use a hard-coded `(w_a, w_s) = (0.25, 0.50)`, not inner-CV weights, while carrying the inner-CV name.**
`bench_r3d_v2.py:258`: `("FUSE_SCHUR_2D_x_R3D_v2", 0.25*K2_tt + 0.25*Kv2_tt + 0.50*(K2_tt*Kv2_tt), …)`. Every arm named `FUSE_SCHUR_2D_x_R3D_v2_lohe_D{64,192}` and `…_nystrom_D192` — i.e. all of `FINDINGS §4.2` and the `FUSE_Lohe_D192_vs_2D_Lohe_D192` contrast — is a fixed-weight fusion, not the pre-registered inner-CV estimator.

### Code / mathematical issues

**P1‑11. Structurally inconsistent kernel diagonals make the spectral arms non-comparable, and make the production fusion provably non‑PSD.**
`bench_r3d_v1.py:238` and `:257` apply `np.fill_diagonal(K_tt, 0.0)` to all RBF and 2D‑E7c train blocks, while the precomputed 3D kernels keep diagonal `1.0` (`r3d_v2_physics.py:838`; `ruzicka_kernel` returns 1.0 on the diagonal). Hence `Kv2_tt` has diagonal `0.30+0.30+0 +0 = 0.60` and `K2_tt` has diagonal `0`. In `build_sym_loo_blocks` (`bench_r3d_v1.py:266-273`) the kNN‑25 mask therefore **admits a dominant self-loop for the 3D/fusion arms and none for the 2D arms**, changing the degree normalisation asymmetrically. This directly contaminates the §4.2 "Nyström vs Lohe gain" cross-arm comparison and plausibly contributes to the H7 null.
Separately, a zero-trace symmetric matrix with non-zero off-diagonals **has negative eigenvalues by construction** — so the production train blocks and every fusion built from them are *not* PSD.

**P1‑12. The "Lean‑4‑certified PSD Schur fusion" branding does not cover the production kernel, and `V2-T4` does not test it.**
`verify_r3d_v2_gates.py:173-180` tests `ruzicka_kernel` on `np.abs(np.random.normal(…, (40,120)))` — dense random non-negative vectors with near-identical L1 norms, giving `K ≈ (1−c)I + c·J` and `min_eig = 0.386`. That construction has essentially **no power** to detect indefiniteness, has unit diagonals (unlike production), and tests a **single** grid point `(0.25, 0.50)` rather than the frozen 8-point grid. It never touches `K_P3D_Ruzicka` on real features, and never touches `K_ROCS_*` at all.

This matters because `K_ROCS_Combo` is an **element-wise maximum over 4 flips** (`r3d_v2_physics.py:830-833`) — a max of kernels is not PSD — and the colour term's aromatic reweighting `0.5(1 + (n̂ᵢ·D_r n̂ⱼ)²)` (`:618`) makes even the per-flip Gram non-PSD in general. `FINDINGS §2` Family 1 claims "PSD Gram kernels (`K_ROCS_*`)" and Family 5 claims `r3d_v2_fusion_kernel_psd`. The abstract theorem (Schur product of PSD is PSD) is presumably fine; **its application to the production object has no certificate and no empirical check.**

**P1‑13. The steering-hook noise floor exceeds or matches several reported "null" effects.**
`eval_e7c_3d_v2_gpu.py:504-509` injects each base's **own** captured hidden state and asserts `mean < 0.05, max < 0.25`. Observed: mean 0.0125–0.0269, max 0.0657–0.1416. Compare the secondary effects these numbers must resolve:

| Contrast | Δ | vs mean hook error (~0.021) |
|---|---:|---|
| `FUSE_v2_vs_2D_only_PMI` | +0.0459 | ~2× |
| `FUSE_v2_nys256_vs_lohe96_PMI` | +0.0162 | **below** |
| `R3D_v2_vs_SIZE_CHARGE_PMI` | −0.0004 | **~50× below** |
| `ATC3_FUSE_v2_vs_2D_only_PMI` | +0.0037 | **~6× below** |

(The round-trip error is partly bf16 re-injection and partly batch/padding-dependent accumulation: extraction uses length-grouped batches of 32 with no padding, scoring uses `B*C` padded rows.) These nulls are therefore **below the harness resolution**, not evidence of equivalence. `FINDINGS §1.3`/`§6.6` treats them as informative nulls. *H8 itself (+0.9954) is ~40× the floor and is safe.*

**P1‑14. The random placebo is a single fixed draw, and there is no live random-embedding control.**
`bench_r3d_v2.py:336`: `X_RAND = np.random.default_rng(20261128).standard_normal((N, 64))` sits **outside** the 20-repeat loop, so all 20 repeats and all 5 folds share one realisation — the `RANDOM_NULL` / `FUSE_SCHUR_2D_x_RAND` floor carries no variance over draws and is exposed to a lucky/unlucky draw, with the inner-CV tuning fitted to that same draw. Live, there is **no** `Z_RAND_nys` arm at all (`prepare_…:237-246`). Given that `Z_SIZE_CHARGE_NULL_nys` passes the H8 test (+0.709 nats, Holm 0.0084), a random-embedding arm is the critical missing control for interpreting what the cross-null test actually certifies.

### Provenance

**P1‑15. `hashes_verified_all_match: true` and `gates_T1_T8_all_pass: true` are hard-coded literals.**
`finalize_r3d_v2_report.py:340` and `:346` write both flags as Python `True`. The script computes `disk_sha256` from disk but **never compares** those digests against the hashes embedded in the result JSONs, and never reads `gates["all_pass"]`. The FINDINGS table is headed "**All Verified Match On Disk**" and the governance line claims numbers come "from the **hash-verified** raw JSONs."

This is aggravated by the fact that the claim is **demonstrably false as stated**: `results_r3d_v2_unified_m8_summary.json:20-21` records `per_model_eval_script_sha256 = 362cc7df…` for `llama3_8b` and `qwen25_7b`, which does **not** match the on-disk `eval_e7c_3d_v2_gpu.py` (`b6e1f477…`). I found no evidence of digest tampering — all recorded values are mutually consistent — so this is a false certification, not falsified data.

**P1‑16. Two of five LLMs in the `5/5` H8 claim were evaluated with code that no longer exists, and the resume path does not guard against it.**
`eval_e7c_3d_v2_gpu.py:448-455` restores cached per-model results if `bundle_sha256` matches — it **does not check `eval_script_sha256`**. So `llama3_8b` and `qwen25_7b` results produced under `362cc7df…` were silently pooled with three models run under `b6e1f477…`. `FINDINGS §6.1` discloses this honestly and asserts "the execution path for `llama3_8b` and `qwen25_7b` (`sdpa`) was unchanged" — but that assertion is **currently unverifiable**, because the old script is not in the repository. Corroborating detail: `results_e7c_3d_v2_gpu.json` has **no `attn_implementation` field** for those two models (present for the other three at `:25824, 38491, 51158`), consistent with the stated 1-line patch; FINDINGS marks them `sdpa*` with an asterisk, which is the right level of honesty. The `5/5 positive, 5/5 Holm‑5` gate is load-bearing for H8, and `qwen25_7b` — one of the two affected — is the weakest member (Δ = +0.257, Holm‑5 p = 0.0074, PMI Bal Acc 5.68% against 3.70% chance).

**P1‑17. All Lean 4 claims are unverifiable from the audited tree.**
`Foundation/Rung2_Matter_3D/MolecularFieldGeometry.lean` is absent (glob returns nothing; `Foundation/Rung2_Matter_3D/**` does not exist). The 1,790 lines, 50 `NodeMeta` nodes, `0 sorry`, axiom list `[propext, Classical.choice, Quot.sound]`, "`lake build Foundation` 8,926 jobs / 0 errors / 0 warnings", and the "3-round independent Opus audit, VERDICT PASS, 0 P0, 0 P1" all rest on unmerged branch `feat/r3d-v2-molecular-field-lean` @ `c14c967`. `finalize_r3d_v2_report.py:190-192` counts nodes by a line-prefix heuristic (`startswith("def node_") and ": NodeMeta" in ln`), which counts *declarations*, not proofs. Nothing in the pipeline greps for `sorry` or checks the build.

---

## P2 — Minor provenance, reporting, and wording

**P2‑1.** `FINDINGS §1.4` claims Nyström "recovered **+4.39 to +5.05 pp across every single arm**" and then, in the same sentence, lists `R3D_v2_full: 21.79% → 24.21%` = **+2.42 pp**. The stated range is wrong at the low end by ~2×; §4.2's own table gives +4.39/+5.05/+2.42. Same error originates in `prepare_e7c_3d_v2_gpu_bundle.py:7` ("+4.4 to +5.1 pp").

**P2‑2.** `FINDINGS §4.3.1` leads with "**+7.53 pp** over `R3D v1.1`'s `2D_E7c_lohe = 23.92%`", comparing a raw-kernel fusion arm against a **Lohe‑D64 spectral** baseline. The matched comparison (+2.58 pp vs `2D_E7c_rawknn = 28.87%`) is given second. Reorder; the Lohe comparison is apples-to-oranges. *(Credit: the 23.92% reproduces the prereg's cited 0.2392 exactly — excellent reproducibility.)*

**P2‑3.** MC p‑value floor. `(1+b)/(B+1)` with B = 10,000 gives a floor of 1/10001 ≈ 9.999e‑5. Reported `p = 0.000100` for `V2-H8` means **b = 0** and should read `p ≤ 1.0×10⁻⁴ (0/10,000)`. Likewise `p_holm8 = 0.0008` is a floor-limited bound (8 × floor), not a point estimate.

**P2‑4.** "PMI log-odds … nats" is a misnomer. `eval_e7c_3d_v2_gpu.py:276` stores **mean per-token** log-probs; `:299` forms `s_target − log mean_{j≠t} exp(s_j)`. `exp(s)` is a geometric-mean per-token probability, so the quantity is a length-normalised calibrated score margin, not a log-odds and not an information-theoretic nat. Rename; drop "nats".

**P2‑5.** Length normalisation favours multi-token verbalizers with low conditional surprisal ("nonsteroidal anti-inflammatory"). `b_cal` absorbs this symmetrically for H8 ✓, but absolute `pmi_bal_acc` and the zero-recall coverage table remain length-biased.

**P2‑6.** `tokenize_class_suffixes_joint` (`:105-107`) verifies suffix-tokenisation invariance on **5 of 1,011** prompts, and those 5 are the first cohort items, not the 189 test bases. Extend the assert to the bases actually scored.

**P2‑7.** ECFP4 leak assert runs only for `r == 0` (`bench_r3d_v2.py:94-96`). Cluster-disjointness is asserted every fold ✓ and the cohort invariant (`max OOF ECFP4 < 0.40`) implies it for all 20 — but run it for all repeats; it costs nothing.

**P2‑8.** `best_ctrl` for H4/H5/H6 is chosen by **test-set mean** over 5 placebos (`:395`). This is *conservative* (it selects the strongest comparator, biasing Δ down), so it is not leakage in a harmful direction — but it should be disclosed, and the max-p-over-placebos should be reported alongside.

**P2‑9.** `V2-T6` (`:206-208`) calls `compute_single_molecule_v2` twice **in the same process** on a deterministic NumPy path — bitwise equality is trivial. It does **not** exercise `compute_rocs_esp_color_matrices` (FP32 MPS, chunked reductions), the only place nondeterminism could arise. "Determinism across repeated runs" is not tested.

**P2‑10.** `V2-T2`'s `max_sym_err = 0.0` and `max_diag_err = 0.0` are **circular**: `r3d_v2_physics.py:836-838` explicitly applies `K = 0.5(K+Kᵀ)` and `np.fill_diagonal(K, 1.0)` before returning. Exact zeros confirm the gate measures the symmetrisation line, not the kernel's intrinsic symmetry. Also, thresholds are looser than prereg (`1e-10` vs `< 1e-11`; `1e-4` vs `< 1e-5`) — immaterial here, since the observed `7.39e-13` and `4.54e-7` pass the stricter prereg values, but align them. Likewise `V2-T3`'s `ROCS(L,L) = 1.0` is identically 1 by construction, and `P2(L) == P2(D)` is trivially 0 (inversion preserves all pairwise distances).

**P2‑11.** `V2-T8` compares only `[a.GetAtomicNum() …] == row["Z"]`. The prereg (`§3`) requires verification against "coordinates **& charges**" — neither is checked, and an atomic-number *sequence* match would tolerate a swap of two same-element atoms.

**P2‑12.** `V2-T1` places its Gauss–Hermite nodes using the product-Gaussian centre `(ax+by)/(a+b)` and width `1/√(a+b)` (`:64-72`) — i.e. it assumes the identity it verifies, and it tests a standalone restatement rather than `_shape_I`/`_esp_I`/`_color_I`.

**P2‑13.** Undisclosed regularisation in `inductive_nystrom_sym_loo` (`build_e6_v4_manifolds.py:224-227`): `safe_lam = where(lam > 0.05, lam, 0.05)` floors the Nyström denominator, and `w = max(lam, 1e-6)^0.5` damps the tail — so "Diffusion Nyström D=192/256" is not a clean rank‑D embedding. The `max(lam, 1e-6)` guard also silently accommodates the indefinite `Kt_tt`.

**P2‑14.** The pooled H8 CI `[+0.4998, +1.4846]` averages margins across the 5 LLMs *before* bootstrapping (`:673-674, 693`), so it reflects donor/base-cluster uncertainty only, **not** model-to-model variation (per-model Δ spans +0.257 to +1.752, a 7× range). The prereg's `5/5` + `≥4/5 Holm` rule is the correct instrument for that and is satisfied ✓ — just state that the CI conditions on these five models.

**P2‑15.** `val_curve` is recorded per arm per model but never reported. It is the direct evidence that the prereg's open question #3 ("live curves still rising at D = 96") is resolved: Nyström `D*` turns over at 192 (never 256; verified 192/192/192/64/192 for the primary arm) while the `lohe96` arm pins at its grid maximum 96 in all five models. Publish the curves.

**P2‑16.** `atc3_cross_null_disjoint_verified` (`same_as_donor: 0, same_as_base: 0`) is **tautological**: ATC‑3 nests inside ATC‑2, and `build_balanced_pairs_and_cross_null:133-137` already forces distinct ATC‑2 classes. The check provides no independent assurance.

**P2‑17.** `ATC3_VERBALIZERS` holds 34 entries for 29 classes, read via `.get(c, c)` (`prepare_…:171`) — a missing key would silently substitute a raw ATC code (e.g. `"J01A"`) as the verbalizer, violating the prereg's "natural verbalizers." Add a coverage assert.

**P2‑18.** `r3d_v2_physics.py:545, 173`: `BONDI_VDW.get(z, 1.70)` and `ATOMIC_MASS.get(z, 12.0)` silently assign carbon's radius/mass to any element outside the 10-element table (Pt, As, Se, Li, Na…), which would corrupt the inertial frame. **I verified by search that no such element appears in the 1,011 SMILES**, so the fallback is never exercised — but add an explicit element whitelist assert before the cohort is ever extended.

**P2‑19.** Minor: §4.1 leaderboard is mis-sorted (`FUSE_SCHUR_2D_x_P3D_2D_topo` at 31.09% listed below `FUSE_ADD50` at 30.27%); `bench_r3d_v2.py:253` comments "D=192 vs D=64 for Lohe **& Nyström**" but Nyström runs only at D=192 (`:265`); `feat2d_all` is computed over all 1,011 molecules (`:445`) and passed to `eval_tier` but never used; in-place mutation at `:463` pollutes the tier-level contrast dicts with `p_holm8_assuming_H8_worst`; `two_level_cluster_test` shares one RNG stream between CI and permutation draws (`bench_r3d_v1.py:148, 160`); `CenteredShellProcrustes.fit` mutates `self.D` (`:132`) so a reported `best_D_val` is the *requested*, not necessarily achieved, dimension.

---

## What I verified as correct — and it is substantial

To be explicit about what withstood attack:

- **All Holm arithmetic is exactly right.** I recomputed every adjusted p-value by hand: offline m=7-of-8 (8×0.0003=0.0024; 7×0.048695=0.340865; 6×0.068693=0.412158; rest capped), unified m=8 (0.0008/0.0021/0.29217/0.343465/0.823916/1.0/1.0/1.0), Holm‑5 per-LLM (0.001/0.0016/0.0016/0.0016/0.007399, monotonicity correctly enforced where 3×0.0005 < 4×0.0004), and all 20 Holm‑20 secondary values. `holm_bonferroni`'s `m = max(len, total_family_m)` + running-max is a correct step-down implementation. **"Assuming H8 worst" is genuinely the conservative choice** (it maximises the other seven multipliers).
- **Cross-artifact numeric consistency is essentially perfect.** Every value in FINDINGS §5.1 (12 arms × 6 fields), §5.2 (5 models), §5.3 (20 contrasts), §4.2, and the §4.1 leaderboard matches its JSON source. The 5‑LLM pooling reproduces exactly: mean_a = −0.019316 → `−0.01931`, mean_b = −1.014708 → `−1.01471`, Δ = 0.995392 → `0.99539`; PMI Bal Acc mean of (14.75, 5.68, 20.84, 17.54, 25.04) = 16.77% ✓; null mean = 1.974% → `0.0197` ✓. All five `D*` values verified against the raw per-model records.
- **No test leakage in the live pipeline.** `b_cal` (`:619-620`) and `b_cal_sham` (`:513-514`) from **val** cross-null / val unsteered; `best_D` from **val** margins (`:611-615`); Procrustes `fit(Z[tr_idx], H_tr)` (`:617`); oracle centroids from `tr_idx` (`:563-566`); `mu_h`/`r_sh` from `H_tr`. `b_cal` is applied **symmetrically** to the real arm and its cross-null (`:626-627`), so the H8 contrast is calibration-invariant — and FINDINGS §6.4 confirms this by reporting the uncalibrated result (+0.9384, p = 0.0001).
- **No transductive leakage offline.** `compute_2d_features_v1` does no corpus-level fitting; z-scoring and the median RBF bandwidth are train-only; the precomputed 3D kernels are genuinely pairwise and sample-independent; `build_sym_loo_blocks` normalises test rows by their own degree and train columns by train degrees, so test rows are mutually decoupled and never touch the train block; Lohe and Nyström row updates are row-decoupled given train-derived `C_tr`/`m_tr`/`U_tr`. V2‑T7's `0.0` drift is structurally earned, not coincidental.
- **The shell projection is a real and strong artifact control.** `transform` (`:144`) returns `mh + r_proj·l2_norm(mapped)@Vhᵀ`, so **every** injected vector — real donor, cross-null donor, both oracles — has identical norm. FINDINGS §1.3's claim to eliminate norm and perturbation-magnitude artifacts is earned.
- **Mathematics spot-checked and correct:** the Gaussian product prefactors `(π/(a+b))^{3/2}exp(−ab/(a+b)d²)` and the ESP pair `(π/2γ)^{3/2}exp(−γd²/2)`; the 4-flip construction *is* exactly symmetric (`D_r` orthogonal and diagonal ⇒ `|D_r x_a − x_b| = |x_a − D_r x_b|` and `(D_r n_i)·n_j = n_i·(D_r n_j)`); `Σ_c cluster_bal_w[c]·cbal[c] ≡ balanced_accuracy` exactly; the sign-flip permutation statistic reproduces `obs_diff` at all-`+1`, and its cluster-size weighting is algebraically identical to the unweighted pair mean; `TRI_BIN_MAP`'s 8-bin folding and the ascending-edge canonicalisation are permutation-invariant.
- **Real runtime guards:** bundle SHA assert (`:383`), positive-control assert `ora_lift > 0.30` (`:570`), hook-sanity assert (`:509`), cluster-leak + `ik14` + multi-ring Bemis–Murcko + ECFP4 asserts (`prepare_…:186-195`), 20-distinct-partition assert, split-SD regression guard.
- **The headline is honest.** Reporting **2/8 PASS, 6/8 FAIL** at the top, and `§1.3`'s explicit "What `V2-H8` does **NOT** prove" — naming `R3D_v2 vs SIZE_CHARGE = −0.0004 nats` in the executive summary — is better calibrated than the overwhelming majority of submissions I review. `§6.1`, `§6.3`, `§6.4` and `§6.6` are genuine disclosures, not boilerplate. Credit where due.

---

## The core scientific reading the paper must adopt

Stripped of framing, the data say:

1. **`V2-H2` is the only surviving offline claim**, and it is weak in substance: a rich 3D kernel beats a 14‑D size+charge baseline — while the *same* kernel **loses significantly to the 2D graph kernel** (−4.85 pp, CI excluding zero).
2. **3D geometry is never shown to add anything over matched 2D.** `P3D_2D_topo` ≥ `P3D_3D` on ATC‑2 (and the 2D control is handicapped by the shared Euclidean-calibrated binning). `FUSE_SCHUR_2D_x_P3D_2D_topo` is the `best_ctrl` in **all three tiers** and beats the full 3D fusion at Tier 1. Live, `FUSE_v2 vs FUSE_P3D_2D_topo` p = 0.228, `vs 2D_only` p = 0.175, `vs FUSE_v1` **negative**, and `R3D_v2 vs SIZE_CHARGE` = −0.0004.
3. **`V2-H8` certifies that the Procrustes map transmits donor-specific information — nothing 3D-specific.** `Z_SIZE_CHARGE_NULL_nys`, the designated *null* descriptor, passes the identical test (+0.709 nats, Holm 0.0084), as do `2D_only`, `R3D_v2_full`, `FUSE_v1` and `lohe96`. Moreover the cross-null is *constructed* so the correct class is excluded (`prepare_…:133-137`), so a functioning steering mechanism drives it toward 0%, not toward chance — its PMI Bal Acc of 1.97% sits **below** the 3.70% chance level. H8's effect size must not be read as signal-above-chance.
4. **The best live arm is the `v1` fusion (17.44%), not `v2` (16.77%)**, and the best offline arm on all three tiers is the *exploratory, parameter-free* pure Schur product — which also **beats the pre-registered inner-CV estimator everywhere** (31.45 vs 31.05; 29.82 vs 28.72; 27.11 vs 26.30). The pre-registered tuning procedure actively hurts. That is the most interesting result in the package and it is currently buried in §4.3.1.

---

## VERDICT

> **MAJOR REVISION REQUIRED — 1 P0, 17 P1, 19 P2.**
> **Reject in present form; the dataset, the leakage discipline, and the statistics are publishable after revision.**

- **`V2-H2` PASS: upheld.** Clean splits, train-only fitting, Holm‑8 = 0.0021 verified. Must be reported adjacent to the significant adverse `R3D_v2 < 2D_E7c` contrast.
- **`V2-H8` PASS: upheld *as the pre-registered contrast*, but the estimator is not the pre-registered one.** The leakage audit on `b_cal`, `D*`, Procrustes and the oracles is clean; the PASS survives substituting the valid sign-flip p and is robust across every kernel/embedder variant. It must be relabelled, renamed, and scoped.
- **The six FAIL verdicts are correctly and honourably reported.** `V2-T5` is a false gate PASS. `V2-H7`'s FAIL is uninformative by construction.
- **No test-data leakage found anywhere** — the single indirect channel (P1‑7) is non-outcome-determinative and is partially disclosed.
- **No evidence of data fabrication or digest tampering.** The one fabricated item is a *measurement* in a gate table (P0‑1) and two *self-certification flags* (P1‑15).

### MANDATORY fixes (blocking)

1. **P0‑1** — Implement the `V2-T5` atom-type comparison; re-express the folding check as `max |d_3D − d_topo|` in Å per the prereg; re-run the gates; delete "0 atom-type mismatch" from FINDINGS §3 until measured.
2. **P1‑15** — Replace the hard-coded `hashes_verified_all_match`/`gates_T1_T8_all_pass` with real comparisons (disk digests vs embedded digests; `gates["all_pass"]`); fail loudly on mismatch. Remove "All Verified Match On Disk" until the check exists, and reconcile the two non-matching per-model eval SHAs with that flag.
3. **P1‑16** — Archive the `362cc7df…` script in-repo **or** re-run `llama3_8b` and `qwen25_7b` under `b6e1f477…`; publish the 1-line diff. Add an `eval_script_sha256` guard to the resume path.
4. **P1‑7 + P1‑10** — Rename the live arm to `Z_FUSE_PURE_SCHUR_2D_x_R3D_v2_nys` and the spectral arms to `FUSE_FIXED_W25_W50_*`. Label `V2-H8` "pre-registered contrast, post-hoc estimator." Disclose that the estimator was chosen from offline CV leaderboards computed on a cohort containing the 189 live test molecules, and cite the `lohe96` / `2D_only` / `SIZE_CHARGE` cross-null results as evidence the choice is not outcome-determinative.
5. **P1‑1** — Use `p_one_sided_signflip` for all live Holm families, per the prereg. Report both p's for every contrast. Re-run Holm‑5/Holm‑8/Holm‑20.
6. **P1‑5 + P1‑4** — Report `R3D_v2_vs_2D_E7c` (both tiers, CI and p) in the §1 narrative beside the H2 PASS. Add CIs and p-values for all three tiers of the `FUSE vs 2D_E7c` claim and drop "across all 3 tiers."
7. **P1‑8** — Promote `P3D_3D_matched` to the primary H3 evidence; add the arm to the §4.1 leaderboard and the matched contrasts to the tables; note that the shared binning handicaps the 2D control, strengthening the negative result.
8. **P1‑11 + P1‑12** — Harmonise kernel diagonals across all arms (or report both conventions) and re-run the spectral ablation. Replace the synthetic `V2-T4` with the **production** `K_P3D_Ruzicka`, `K_ROCS_Combo`, `K_R3D_v2` and all 8 grid points; publish `min_eig`. Scope §2 Family 1/5 to the abstract theorem and state plainly that the flip-maximised `K_ROCS_Combo` and the zero-diagonal production blocks are **not** PSD.
9. **P1‑17** — Merge the Lean file (or vendor it) and archive the `lake build` log, the `sorry`/axiom grep, and the prior audit before any "Lean‑4‑certified" claim is made. Replace the `def node_` line-count heuristic with a real proof check.
10. **P1‑13** — Publish the hook round-trip error as an explicit **resolution floor** and re-label every secondary contrast whose |Δ| falls below it as "below harness resolution," not as a null. Reduce the floor (fp32 injection, matched batching) if those nulls are to be claimed.
11. **P1‑3** — Apply Holm over the ~26 exploratory offline contrasts and report the adjusted values for the two headline exploratory claims.
12. **P1‑2** — Either resample the shared cluster set once per bootstrap replicate (one weight per cluster, applied through both roles) or drop "two-way donor×base"; state that the design is a 1:1 matching with aliased factors.

### OPTIONAL (strongly recommended)

- **P1‑9** — Report the discarded Lohe participation ratio at D=64/192 to substantiate the `gamma_nem` rank-collapse mechanism; add a `gamma_nem` sweep so the rank hypothesis is actually tested.
- **P1‑14** — Re-draw `X_RAND` per repeat (≥5 seeds) and add a `Z_RAND_nys` live arm.
- **P1‑6** — Replace "monotonic" with a formal tier×representation interaction test, or label it as a hypothesis for a pre-registered follow-up; address the N / chance-level confound.
- **Reframe the paper around the honest result.** The parameter-free Schur product beating the pre-registered inner-CV estimator on all three tiers, and Nyström beating Lohe by up to +5.05 pp, are the genuine methodological contributions here. A paper titled around *"matched 2D-topological controls dissolve apparent 3D pharmacophore gains, and a parameter-free Schur product outperforms tuned conical fusion"* is publishable and considerably more valuable than one defending a 2/8 scorecard.
- P2‑3, P2‑4, P2‑14, P2‑15 — floor notation, metric renaming, CI scoping, and publishing the `val_curve` data are cheap and materially improve credibility.
