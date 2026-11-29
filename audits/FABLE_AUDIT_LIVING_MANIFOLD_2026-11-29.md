# Adversarial Audit — `LivingPlatonicManifold` Engine, Tests, Benchmark, JSON & FINDINGS (2026-11-29)

## Verdict: **CONDITIONAL PASS** — **0 P0, 5 P1, 14 P2**

The core results stand, with no leakage and no FINDINGS-vs-JSON mismatch. Five things need fixing before release:

- Experiment B is not reproducible run to run.
- The "matched-time" DiD control is not time-matched.
- The leverage baselines are strawmen.
- The A2 atlas is silently rank-deficient.
- One Section 4 summary range is wrong.

No repository file was modified. All checks ran in memory with bytecode and pytest cache disabled. I did not rebuild the Lean project; Lean checks are source-level only.

## Summary checklist

| Area | Result | Notes |
|---|---|---|
| **A. Engine correctness & hygiene** | Pass with caveats | 17/17 tests pass; zero `<home>/` in both files; invariants verified. P1-4, P2-7 to P2-13. |
| **B. Leakage & isolation** | Pass on leakage; fail on baseline fairness | No train/test, banlist, vocabulary, descriptor, InChIKey-14 or LLM-label leakage found. P1-3, P2-1, P2-2. |
| **C. Statistical validity** | Pass with caveats | Holm-16/Holm-20, MC floors and `C = 118` all recompute exactly. P1-2, P2-5, P2-6. |
| **D. Numeric fidelity & reproducibility** | Fidelity pass; reproducibility fail for Exp. B | Every table cell and prose number matches the JSON. Experiment A, A3 and Gate 0 reproduce; Experiment B does not (P1-1). |
| **E. Claim calibration & Lean** | Pass with caveats | Experiment A's negative result is reported honestly. 13 of 14 cited Lean names exist as theorems. P1-5, P2-3, P2-4, P2-12, P2-13. |

## P0 findings

None.

## P1 findings

**P1-1. Experiment B is not reproducible; it depends on Python's per-process string-hash seed.**
- **Where:** `experiments/zero_nn_platonic_plm/build_e6_v4_manifolds.py:69-75` builds the vocabulary from `set(...)` iteration order. The bench pins BLAS threads (`bench_living_manifold_surprise_5llm.py:46-49`) but not `PYTHONHASHSEED`.
- **Evidence:** Features, k-NN edge pattern and H-side arrays are identical across processes; `K` agrees to 12 decimals. Only last-bit values differ, yet the `Zp64` chart Gram norm moves by about 3e-5 relative. With `PYTHONHASHSEED=0`, two runs are bit-identical.
- **Likely mechanism:** eigenvector conditioning through two spectral truncations (minimum adjacent eigen-gap 1.15e-5 in the 256-mode atlas; relative gap 2.5e-4 to 2.3e-3 in the top-64 PCA chart). I did not isolate this further.
- **Size of the effect** (bench's own `run_experiment_b`, same thread pinning, versus the committed JSON):
  - 50 of 90 (protocol, N, method) Top-10 cells differ.
  - Largest shifts: B2 `ablation_fps_Z256` N=32 16.01 vs 14.79; B1 `ablation_fps_Z256` N=64 25.71 vs 24.91; B1 `leverage_ridge_topk` N=16 7.15 vs 6.36.
  - The N=900 reference moves from 48.62% to 48.68%.
  - The "deterministic" index-0 check is not deterministic: SM N=16 is 8.84% vs the reported 7.50% (FINDINGS line 253).
  - Test deltas move by up to 0.76 pp, and one Holm call flips: B1 N=256 vs `leverage_spectral_topk`, 0.0460 → 0.0510. That is the bound quoted at FINDINGS line 54.
- **What is stable:** `max_surprise_sm_eps1` at N=64 (29.22%) and N=128 (36.78%) were identical in all three runs; SM-vs-random deltas moved by 0.05 pp or less.
- **Fix:** sort the vocabulary (`kept = sorted(...)`, as `raw_tfidf_cosine_at` at bench line 222 already does). Record the hash seed in the JSON, re-run, and report spread over at least 5 seeds. Drop "deterministic" at FINDINGS lines 149 and 253 until this is done.

**P1-2. The "matched-time ID decay control" is matched on arrival count, not stream time, and it flips the sign of the conclusion on three folds.**
- **Where:** bench lines 445-456 take the first/last *k* OOD arrivals and the first/last *k* ID arrivals. FINDINGS lines 45, 119-130, 135.
- **Evidence:** In imbalanced folds these sit at different stream positions. For `cardio_renal_hema` (n=205): OOD head at mean position 35 vs ID head at 4; OOD tail at 151 vs ID tail at 198. ID decay is therefore inflated.
- **Re-computation** with ID items in the same stream windows, 150 permutations:

| Fold | Reported DiD (5 perms) | Time-matched DiD (± SE) |
|---|---:|---:|
| `D2_countries` | +0.0074 | +0.0052 ± 0.0008 |
| `D3_cities` | −0.0068 | **+0.0088 ± 0.0005** |
| `D4_languages` | +0.0208 | +0.0266 ± 0.0011 |
| `D5_products` | +0.0124 | +0.0184 ± 0.0009 |
| `CNS` | −0.0036 | **+0.0076 ± 0.0006** |
| `anti_infective` | +0.0062 | +0.0122 ± 0.0006 |
| `immune_inflam` | −0.0356 | **+0.0028 ± 0.0007** |
| `cardio_renal_hema` | −0.0441 | −0.0041 ± 0.0007 |

- **Consequence:** excess OOD adaptation is positive on 7 of 8 folds, not "only 4/8". It is still small, so "online hurts global AUROC" stands.
- **Noise:** the reported values carry no uncertainty; per-permutation SD is 0.006 to 0.021, so several reported signs are within 1 to 2 SE of zero.
- **Fix:** use a position-matched control with at least 100 permutations and SEs; rewrite those lines.

**P1-3. The leverage baselines are deterministic top-k strawmen, and the "+10 to +12 pp" margins overstate the gain.**
- **Where:** bench lines 875-884 and 918-921. Scores are computed in `K_tt` eigenvector space (correlation with leverage in the `Zp64` chart is 0.03) and the top-N rows are taken with no sampling.
- **Evidence** (one in-memory run with unpinned BLAS threads; Top-10 %, SM minus baseline with 95% CI):

| Baseline | N=64 | N=128 | N=256 |
|---|---:|---:|---:|
| Leverage-score *sampling* on `Zp64`, 10 seeds | 24.00 → +5.22 [2.95, 7.98] | 32.50 → +4.27 [2.24, 6.71] | 39.79 → +1.56 [0.39, 2.89] |
| k-means++ D² sampling on `Zp64` | 23.54 → +5.69 | 33.52 → +3.25 | 39.50 → +1.85 |
| Top-k leverage on `Zp64` | 14.79 | 23.62 | 32.72 |

- **Consequence:** properly sampled leverage performs like random. SM still wins, but by about +4 to +5 pp, not the bolded +11.55 / +12.05 (FINDINGS lines 52-54, 234-251).
- **On the 1-draw vs 10-draw question:** the cluster sign-flip test is valid conditional on the subsets, but each leverage baseline is a single subset with no selection variance, and per P1-1 that subset itself moves between runs.
- **Fix:** add the sampled, chart-matched baseline; relabel top-k as a known-weak control.

**P1-4. The "full-rank" atlas is silently rank-deficient in Experiment A2.**
- **Where:** `zero_nn/burg_resolvent.py:329-334` gives zero weight to non-positive eigenvalues, leaving all-zero columns. `effective_dim` (`living_manifold.py:577-581`) still reports the requested dimension, with no warning.
- **Evidence:** A2 atlases at "dim = 64" have true rank 42 (`CNS`), 43 (`anti_infective`), 59 (`immune_inflam`) and 61 (`cardio_renal_hema`). A1 (128) and the D=256 atlas are full rank.
- **Consequence:** FINDINGS line 82 ("`dim = 64`") and line 46 ("already full-rank anchor span") are wrong for A2. Conclusions are unaffected because all embedding-based scores share the same embeddings.
- **Fix:** warn and expose the true rank (or truncate to positive modes); state the ranks in FINDINGS; soften "full-rank" in the module docstring (lines 9, 451).

**P1-5. FINDINGS line 262 cherry-picks the FPS advantage.**
- It claims "+3.95 to +6.33 pp over farthest-point sampling" for "N ≈ d to 2d".
- At N=64 and 128 the four values are +2.50 and +3.95 (B1), +1.87 and +4.90 (B2). The two N=64 values are not Holm-significant.
- The +6.33 is B2 at N=256, which is 4d.
- **Fix:** state "+1.87 to +4.90 pp, Holm-significant only at N=128".

## P2 findings

1. **B2's `d_proj = 64` is silently clamped to N−1** (`procrustes.py:51-52`; documented at `living_manifold.py:795-796`). Effective rank is 15 at N=16, 31 at N=32 and 63 at N=64. It runs cleanly and applies equally to all methods, but FINDINGS lines 55, 148 and 216 and the JSON do not disclose it. Fix: record `d_eff` per budget.
2. **B1 at N < 64 is an underdetermined Procrustes fit** (bench line 765). The rotation on the unseen 64−N directions is an arbitrary LAPACK choice. Twenty equally optimal rotations gave Top-10 of 8.74 to 11.92% at N=16 and 14.79 to 18.60% at N=32 (one LLM, one draw). Fix: restrict R to the anchor span or mark those rows ill-posed.
3. **"Exact Geometric Cause" (FINDINGS line 46) is an untested hypothesis.** The discarded pre-normalization radius `‖k·P_op‖` scores AUROC 0.47 to 0.66 on A2, against 0.76 to 0.92 for the raw kernel. The radius is not where the signal goes; the loss more plausibly happens earlier, in the per-query degree normalization (`nematic_lohe.py:62-64`), as line 133 already hints. Fix: reword and add an ablation.
4. **"Tracks log-det volume monotonically" (line 56) is false as stated.** Across the 9 methods Spearman is 0.82 to 0.95, with 2 to 6 rank inversions per budget. One is in the cited example: Rand 36.65 > SM-Z256 36.17 in log-det, but 23.49 < 24.03 in Top-10. Fix: say "strongly rank-correlated".
5. **The static-vs-online contrast tests a score averaged over 5 permutations** (bench lines 474, 508), which is not a single causal stream. Its AUROC differs from the per-permutation mean by up to 0.07 (`D4_languages`: 0.2218 vs 0.2924). Line 83 discloses this. Fix: run a per-permutation paired contrast.
6. **The cluster bootstrap is anti-conservative with few OOD clusters.**
   - A null simulation of a `D5_products`-like fold (8 OOD clusters) gave type-I error 0.107 at nominal 0.05, with CI coverage 0.89. With 18 or more clusters it was 0.052 to 0.065.
   - Clusters appearing in both strata (2 in `D3_cities`, 6 in `CNS`, 7 in `immune_inflam`) are resampled independently.
   - Holm is applied per family (four families, no global control).
   - Fix: flag folds under about 15 clusters.
7. **"Exact 0.0 inter-query drift" holds for batch composition only.** Same shape, permuted and sub-batch are all bit-exact, but `ingest()` and `ingest_batch()` embeddings differ by up to 2.8e-16. The anchor-drift gate is true by construction (read-only array). `P_op` and the Nyström bath arrays are still writable.
8. **No input validation.**
   - A NaN in `k_cross` permanently poisons `P_t` (`living_manifold.py:928-941`).
   - NaN or inf in a pool raises a bare `IndexError` (line 418).
   - A NaN query to `ratio_margin_score` is silently treated as a zero vector (lines 305-307).
   - NaN `delta` passes the constructor.
9. **`ratio_margin_score` edge cases contradict its docstring.**
   - Exact ties return 1 − 1e-12, not ≥ 1 (line 279).
   - Invariance "for all c > 0" breaks under norm under/overflow (c = 1e-170 or 1e200 changes the top-1 class).
   - The `d₁ == 0` fallback `s2/eps` (lines 320-325) is not scale-invariant.
10. **`select_max_surprise_subset` telescoping is exact only when well-conditioned.** Error is 1.4e-14 at `eps0 = 1`, but 5.9e-6 at `eps0 = 1e-10` and 1.9e-4 with rows scaled by 1e6, with no warning. `refresh_interval=0` and a float `k` are silently coerced.
11. **The over-whitening guard mislabels `delta`** (`living_manifold.py:539-555`). A small `delta` causes spectral concentration, the opposite of whitening: participation ratio fell from 59 to 9 to 1.3 of 64 at `delta` = 0.5, 1e-2, 1e-4. The collapse is already severe at 1e-2, ten times above the 1e-3 threshold, with no warning. The cited Lean theorems do not address ridge thresholds.
12. **Lean citation errors and scope.**
    - `OrthogonalHubFactorization` (`living_manifold.py:51-52`) is a separate module, not a declaration in `PlatonicProcrustes.lean`; the relevant theorems are `orthogonal_procrustes_optimal` and `exists_orthogonal_procrustes_minimizer`.
    - Module 17 proves `sepRatio` and Apollonius facts only, not the cosine-affinity or d₂/d₁ ratios it is cited for (lines 267-268).
    - The resolvent theorem (Thm 3.7) covers a full-spectrum, mass-constrained τ; the implementation truncates and uses τ = λ_top + δ.
13. **Isolated queries get surprise 0**, the least novel score, though they are arguably the most novel (`living_manifold.py:168`). This affects 5 of 629 held-out items and at most 0.01 AUROC.
14. **Test and hygiene gaps.**
    - `test_ood_novel_orthogonal_cluster_surprise_and_monotonic_adaptation` (tests lines 132-188) mostly exercises a local `_sm_step`, not the engine; `Z_all` at line 182 is dead code.
    - No tests cover `k=0`, `k=N`, zero vectors or NaN.
    - The bench hard-codes a home-directory path at line 69.
    - A3 checks scale invariance on only 20 items (line 699).
    - Macro means average already-rounded fold values (lines 588-591).
    - "Nearly match" at FINDINGS line 52 describes a 2.66 pp gap.
    - I measured 1.91 s for the test suite, not 0.89 s.

## What held up

- **Tests and hygiene:** 17/17 pass (7 new + 10 existing). Zero `<home>/` in `living_manifold.py` and `test_living_manifold.py`, and none repo-wide in `platonic-manifolds`.
- **Numeric fidelity:** every cell in Tables A1, A2, A-Stats, A-Online, B1, B1-PerLLM, B2 and B-Stats, plus all Gate 0, A3 and prose numbers, matches the JSON at displayed precision (0 mismatches). Bolding matches Holm < 0.05.
- **Reproduction:**
  - Experiment A re-ran with 0 differing JSON leaves, including bootstrap CIs and p-values.
  - A3 re-ran with 0 differences.
  - Gate 0 reproduced `logdet_0 = 379.239699`, gain `99.622376`, and exact 0.0 drift in all three modes.
  - Throughput re-measured at 0.16 to 0.26 ms/item.
- **Engine invariants:**
  - Telescoping and inverse fidelity are below 6e-14 for `eps0` from 10 down to 1e-12 in the streaming engine.
  - `reset_surprise_state` restores `P_0` bit-for-bit.
  - Batch and sequential surprise agree to 8e-17.
  - Compass attachment resets on refit.
- **Subset selection:**
  - The fast Loewner selection matched brute-force greedy in 203 of 300 random trials; all 97 divergences were the first-step all-equal tie on unit rows, which the engine breaks by lowest index by design. I did not re-run the brute force with that tie rule to confirm 300/300.
  - The no-refresh, every-step-refresh and default paths gave identical 600-step sequences.
  - `k=0`, `k=1`, `k=N`, zero vectors, duplicates, empty pools and `Z_initial` all behave correctly.
- **Leakage:**
  - 0 subject overlap between train and held-out.
  - Vocabulary, IDF, banlist, k-NN normalization and descriptor standardization are all fit on anchors only.
  - Held-out rows couple only to anchors.
  - No InChIKey-14 block crosses a split.
  - No LLM activations are used in selection.
  - H-side PCA is fit on train rows only and without pairing.
- **Statistics:**
  - Holm-16 and Holm-20 recompute exactly from the JSON p-values.
  - MC floors are correct (0.0005 → 0.0080; 0.0001 → 0.0020).
  - `C = 118` is confirmed.
  - Sign-flip and bootstrap weighting are correct.
  - Seed-level paired checks agree with the cluster tests:

| Budget | SM − random | SM − FPS |
|---|---|---|
| N=64 | +5.72 pp, 10/10 seeds, t = 6.3 | +2.59 pp, 9/10 seeds |
| N=128 | +4.90 pp, 10/10 seeds, t = 12.1 | +4.07 pp, 10/10 seeds |

- **Calibration:** Experiment A's negative result is reported plainly: raw kernel beats static SM on 4/4 ChEMBL folds, and online updating lowers AUROC on 8/8. The exploratory scope and the statement that Lean does not cover empirical accuracy are accurate.
- **Lean:** all 13 cited theorems exist with matching statements, including the Theorem 1.5 numbering, the 1c(b) witness constants and the `(1 + s²/σ²)²` factor. The six cited files contain no `sorry`.

I wrote a short remediation plan to `<home>/.claude/plans/you-are-performing-an-synchronous-hickey-of-20ca35a9-d845-493a-bbcb-b7fb4531e304.md` (outside the repositories). The empty `FABLE_AUDIT_LIVING_MANIFOLD_2026-11-29.md` in the experiment directory was left untouched.


---

# Round-2 Adversarial Verification Audit — LivingPlatonicManifold (v2.0.0, 2026-11-29)

## Verdict: **PASS** — **0 P0, 0 P1, 4 P2** (1 remaining from Round 1, 3 new)

All five Round-1 P1s are closed and the committed JSON reproduces exactly. The four P2s are wording or disclosure edits to FINDINGS (plus one bench docstring line); no number changes and no re-run is needed.

No repository file was modified. All checks ran in memory with bytecode and the pytest cache disabled, and the bench's JSON write was intercepted. Lean checks are source-level only; I did not rebuild the Lean project.

## Disposition of Round-1 P1s

| ID | Status | Evidence |
|---|---|---|
| **P1-1** hash-seed reproducibility | **Closed** | Two full runs of `main()` at `PYTHONHASHSEED=0` and `777`: 0 of 3,688 non-timing JSON leaves differ from the committed file in either run. SHA-256 of 39 intermediate arrays (all fold couplings, `Kt_tt`, `Z256`, `Zp64`, index-0 selections) is identical across seeds. See new finding N-1 for the residual. |
| **P1-2** position-matched DiD | **Closed** | OOD and ID windows align within 1.2 stream positions. SE is `sd/√150`. Under a label-shuffled null the estimator is unbiased (−0.0004 to +0.0004, \|t\| ≤ 1.1). DiD is positive on 7 of 8 folds (t = 6.4 to 22.5) and null on `cardio_renal_hema` (+0.0008 ± 0.0006). A nearest-position matching variant gives the same 7 of 8. |
| **P1-3** fair leverage / k-means++ baselines | **Closed** | Both run 10 seeds on `Zp64` and sit in a unified Holm-20 family that recomputes exactly. Top-k leverage is labelled secondary with its own Holm-15. The bench's leverage is from the pre-normalization PCA chart; leverage of the row-normalized chart is a weaker baseline (23.18 / 31.93 / 39.67 vs 25.28 / 33.65 / 40.26), so the stricter one was used. |
| **P1-4** `active_rank` | **Closed** | Independent `matrix_rank` gives 42, 43, 59, 61 of 64 on A2, matching engine, JSON and FINDINGS. The rank warning fires on all four A2 folds; A1 (128/128) and Gate 0 (256/256) are full rank. |
| **P1-5** Section 4 ranges | **Closed** | All four ranges and every Holm-20 statement on line 287 match the JSON, including the FPS range (+0.60 to +4.85, with +6.43 flagged as N = 4d). |

## Disposition of Round-1 P2s

| ID | Status | Note |
|---|---|---|
| P2-1 `d_eff` clamp | Closed | `b2_d_eff` = 15, 31, 63, 64, 64 in JSON and FINDINGS. |
| P2-2 B1 underdetermined at N < 64 | Closed | Marked ill-posed in JSON, Table B1 and the protocol text. |
| **P2-3 "exact geometric cause"** | **Partly closed** | Ablation added, but the new causal sentence is again stronger than the evidence. See R-1. |
| P2-4 "monotonic" log-det | Closed | Now "strongly rank-correlated", with per-budget Spearman values. |
| P2-5 averaged online score | Closed | Per-permutation paired delta over 150 permutations, mean ± SE. |
| P2-6 cluster bootstrap caveats | Closed by disclosure | Low-cluster flag, shared-stratum counts and per-family Holm are all stated. |
| P2-7 drift wording, writability | Closed | Wording scoped to batch composition; `Z_anchors`, `P_op`, `P_init` and Nyström arrays are read-only. Nit: ODE-mode rows differ by ≤ 1.7e-16 between batch sizes, and private ODE-bath arrays are still writable. |
| P2-8 input validation | Closed | NaN/inf rejected at every public entry; `P_t` unchanged after a rejected ingest. |
| P2-9 `ratio_margin_score` edges | Closed | Exact ties return 1.0; invariant from 1e-300 to 1e300. |
| P2-10 telescoping conditioning | Closed | Documented; strict `k` and `refresh_interval` validation. Fast selection matches brute force 200/200 with the lowest-index tie rule. |
| P2-11 guard mislabel | Closed | Separate concentration warning at `delta < 0.05`. |
| P2-12 Lean citations | Closed | All 15 cited theorems exist in the named files; scope notes added. |
| P2-13 isolated queries | Closed | `is_isolated` flag, documented, counts in JSON. |
| P2-14 tests and hygiene | Closed | Test now drives the engine; edge cases covered; home path removed; A3 on all 628 items. Nit: unused `rng` at test line 149. |

## Remaining and new findings (all P2)

**R-1 (Round-1 P2-3, partly closed). The signal-loss attribution is over-stated.**
- **Where:** FINDINGS lines 48, 139 and 288 say the primary loss "occurs during per-query k-NN degree normalization".
- **Problem:** the reported two-point comparison (0.7606 → 0.5589) bundles query normalization, anchor scaling and the `P_op` projection.
- **Finer ablation, A2 macro AUROC:**

| Stage | AUROC |
|---|---:|
| Raw top-25 sum (before normalization) | 0.7606 |
| Degree-normalized row: sum / L2 / max | 0.7256 / 0.7866 / 0.8259 |
| Unweighted projection onto retained eigenvectors | 0.7495 |
| Resolvent-weighted radius (as reported) | 0.5589 |
| Same radius with query normalization undone | 0.7025 |

- **Reading:** degree normalization alone leaves the signal largely intact. The sharpest single drop is at the resolvent weighting inside `P_op`; undoing query normalization recovers part of it.
- **Fix:** say the loss appears when the degree-normalized row passes through the resolvent-weighted operator. The "not during final spherical projection" half is correct.

**N-1 (new). Results are hash-seed-exact but not robust to last-bit input changes, and this is not disclosed.**
- I re-ran Experiment B three times with 1-ULP relative noise on the coupling matrices.
- 36 to 41 of 60 B1 Top-10 cells and 23 to 25 of 60 B2 cells changed, by up to 0.84 pp (B1) and 1.48 pp (B2).
- Primary deltas moved by up to 0.72 pp (B1) and 1.48 pp (B2).
- All 16 Holm-significant primary contrasts stayed significant in all three runs. One non-significant contrast became significant in two runs (B1 N=256 vs k-means++, 0.2646 → 0.027 / 0.042).
- Some displayed p-values are not stable: B1 N=128 vs k-means++ moved from ≤ 0.0020 to 0.0266 in one run.
- Related: the bench docstring says the new builder "matches `bv4` mathematically". The Wikipedia block does (4e-16), but the Wikidata block differs in 376 of 37,960 nonzeros through k-NN tie-breaking.
- **Fix:** add one sentence on this sensitivity near line 79 and soften the docstring.

**N-2 (new). The Experiment B headline over-claims.**
- Line 52 says "HOLM-20 SIGNIFICANT WIN AGAINST ALL 4 FAIR CHART-MATCHED CONTROLS".
- That holds only for B1 at N=128. At N=64 FPS is not Holm-significant on either protocol, and B2 never has all four.
- The bullets beneath it are accurate; only the heading needs rewording.

**N-3 (new). Two prose slips.**
- Line 141 says head and tail positions align "within < 1 stream step". `D5_products` tail is 556.8 vs 555.6, a gap of 1.2.
- Line 56 puts `MRR = 0.1618` inside the `eps0=10` parenthetical. That is the `eps0=1` MRR; `eps0=10` is 0.1642.

## What held up

- **Tests and hygiene:** 17/17 pass in 0.77 s (7 new + 10 existing). Zero `<home>/` anywhere in `platonic-manifolds`, the bench, FINDINGS or the JSON.
- **Numeric fidelity:** 861 table cells and prose anchors machine-checked against the JSON with 0 mismatches.
  - Tables B1, B1-PerLLM, B2 and B-Stats: 645 cells.
  - Gate 0, A1, A2, A-Stats, A-Online and A3: 216.
  - Bolding matches the maxima and Holm < 0.05 throughout.
  - The remaining prose numbers were checked by hand; the only slips are in N-3.
- **Statistics:**
  - Holm-12 (both families), Holm-20 (both protocols) and Holm-15 (both) recompute exactly.
  - Monte Carlo floors are correct.
  - `C = 118` is confirmed.
  - SM beats all four fair baselines on every LLM at N=64 and 128.
- **Leakage:** the train coupling block is unchanged when the held-out set changes; vocabulary, IDF, banlist and descriptor scaling are fit on anchors only.
- **Engine:**
  - Batch reordering is bit-exact in all three modes; single vs batch differs by ≤ 3.3e-16.
  - Telescoping error is 7e-15 at `eps0 = 1`.
  - Refresh paths give identical selections.
- **Calibration:** Experiment A's negative result is still reported plainly, and the Lean scope statement is accurate.

Limits of this audit: hash seeds tested were 0 and 777 (FINDINGS cites 987654321, which I did not run), and the ULP test used three perturbation seeds.

I wrote a short remediation plan for the four P2s to `<home>/.claude/plans/you-are-performing-a-clever-wolf-of-034ed238-fa07-4e7c-9a3c-fdcfaeace2d2.md`, outside the repositories.
