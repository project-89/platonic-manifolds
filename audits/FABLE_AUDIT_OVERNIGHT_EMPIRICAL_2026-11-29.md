Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 4 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Audit: overnight spectral-dynamics suite (2026-11-29)

## Verdict: FAIL as written

The raw numbers are faithful and I found no test-label leakage, but two headline claims do not survive controls. The data can be kept; the document's interpretation of Pillars 2 and 3 cannot.

| Checklist item | Result |
|---|---|
| A. Numeric fidelity | CONDITIONAL PASS — every table cell matches its JSON; eight items in the prose are wrong or absent from any JSON |
| B. Leakage | PASS — no test-label leakage found; one fail-closed bypass in the directed-link block |
| B. Baseline fairness | FAIL — the decisive asymmetry is P0-1 |
| C. Statistics | FAIL — independence violated, no multiplicity control, selective reporting |
| D. Package hygiene | CONDITIONAL PASS — no correctness bug found; P2 items only |

**Method.** I read all 11 files plus the helpers they import, and modified nothing in either repo. I re-ran the 5-seed ablation and the MQAR harness in memory (`python3 -B`, no files written) with extra control arms. The only file written is a remediation plan outside the repo, at `~/.claude/plans/you-are-an-independent-giggly-thimble-of-f7f5097a-88aa-474c-bbb8-d4045ff03dc1.md`.

**Not done.** I did not re-run Pillar 1 end to end, build the Lean file, or run pytest. I skipped the `agent_context_sync.sh` / `agent_registry_check.sh` scripts because they may write to the repo.

All script and JSON paths below are in `experiments/zero_nn_e7_frontier/`; "FINDINGS" is the findings document there.

## P0-1: the Pillar 2 gain is not from tracking

The frozen baseline is scored on held-out embeddings built from the 30% features (`bench_adiabatic_ablation_5seed.py:277`, `bench_adiabatic_gauge_tracking_5llm.py:190`). Every ODE arm re-inserts held-out rows using the 100% kernel rows. The arms therefore differ in information, not only in dynamics.

Controls that keep the anchors frozen at t=0 and only re-insert held-out rows with fresh features match or beat the trackers:

| Arm (frozen `R_0`, Top-10 at 100%, 5 seeds) | Mean ± SD |
|---|---:|
| `frozen_res_t0` (stale rows) | 50.09 ± 0.42 |
| `eigh_procrustes_oracle` (chained stitch) | 55.78 ± 0.38 |
| `burg_a1_adiabatic` | 56.85 ± 0.67 |
| Control: Burg, frozen anchors + fresh rows | 57.81 ± 1.15 |
| Control: frozen t0 eigenbasis + fresh rows (no eigh, no ODE, no stitch) | 57.55 ± 0.83 |
| `nematic_auto_adiabatic` | 57.60 ± 0.46 |
| Control: nematic-auto, frozen anchors + fresh rows | 58.73 ± 0.81 |
| Control: Burg, tracked anchors + stale rows | 48.91 ± 0.99 (frozen Burg t0: 50.05) |
| `ref_refit_R_at_100pct` | 59.78 |

- **Tracking costs about 1 pp.** Burg tracked minus frozen-anchor: −0.96 pp, CI [−1.46, −0.46], 0/5 seeds. Nematic-auto: −1.13 pp, CI [−1.67, −0.59], 0/5 seeds.
- **Fresh rows are the whole effect.** Frozen eigenbasis with fresh rows beats the frozen baseline by +7.47 pp (CI [6.22, 8.74], 5/5 seeds); it also beats tracked Burg on 5/5 seeds.
- **Not unique to Lohe.** A static closed-form operator (`P_op` from t=0) has the same "gauge memory", trivially, because it is the same basis.
- **Claims affected.** FINDINGS L37–43: "Intrinsic Physical Gauge Memory", "Unique Dynamical Superpower", "automatically parallel-transports", and "77.5% of the upper bound" (no tracking gets 89%).

**Fix.** Add the control arms to both Pillar 2 benches and rewrite the section around them. If anchor tracking is to be tested, design a task where anchor motion is needed, for example new train anchors arriving.

## P0-2: the Pillar 3 speedup is a baseline artifact

The `causal_nem` timings use `causal_prefix_covariance`, which materialises a `(T,D,D)` tensor (`bench_causal_prefix_nematic.py:42-54, 114-115`). The package's own running-sum nematic (`zero_nn/causal_nematic.py:22-51`) computes the same force. In the same MQAR harness it reproduces every `causal_nem` accuracy exactly and is faster than Sherman–Morrison:

| Size | `(T,D,D)` cumsum nematic | Running-sum nematic | Huber Sherman–Morrison |
|---|---:|---:|---:|
| m=16, D=32 | 2.4 s | 0.95 s | 1.2–1.4 s |
| m=32, D=64 | 16.4 s | 2.7 s | 3.8–4.5 s |
| m=48, D=128 | 51.0 s | 7.4 s | 9.8–10.5 s |

- **Speed.** Against the fair baseline, Sherman–Morrison is about 1.3–1.5× slower, not 5–6× faster.
- **Accuracy.** Parity within noise (binomial SE 1.3–1.8 pp); Huber loses at m=48 (79.3% vs 81.8%).
- **Why parity.** Huber converges to the quadratic nematic as ε₀ grows; at ε₀=120 the tangent forces differ by only 7–18%.
- **Claims affected.** FINDINGS L48, L54, L129–130.

**Fix.** Add a running-sum nematic arm and restate the result. The Burg small-ridge failure and the algebraic invariants stand.

## P1 findings

| ID | Where | Finding | Fix |
|---|---|---|---|
| P1-1 | `results_causal_sherman_morrison_burg.json:261-356`; `bench_causal_sherman_morrison_burg.py:260-268, 314-327` | The Huber block has no generating code on disk. It sits after `elapsed_s`, and the JSON was written 9.5 min after the script was saved (run length 249 s). The packaged Huber force reproduces all 12 tabulated accuracy cells exactly, so the numbers are real, but the causality value, the `2.87e-16` identity and the timings have no driver. | Put the sweep and both invariants in `main()` and regenerate in one run. |
| P1-2 | FINDINGS L42, L104; `bench_adiabatic_ablation_5seed.py:115-133, 254-256, 298-306` | "Beats the oracle, p = 0.0037" is fragile. The 629 entities fall in 118 objects (99 share "French"), 12 relations and 6 domains, and ranks are mutually dependent because the candidates are the same 629. Cluster-level sign-flip gives p = 0.027 (object) and 0.071 (relation). Against a direct stitch to `Z0_res[:n_tr]` the margin is +0.72 pp, p = 0.049 entity-level and 0.09 object-level. Six tests are unadjusted. | Cluster sign-flip and bootstrap; Holm across the family; add the direct-stitch arm; drop "oracle". |
| P1-3 | FINDINGS L24 | "Leakage asserted programmatically before every benchmark" is false. Neither Pillar 2 script contains an `assert`; Pillar 1's gate (`bench_pareto_burg_resolvent_directed_5llm.py:259-260`) covers only Burg insertion. I ran the same gate on nematic, Nyström, resolvent and heat kernel, and all show 0.0 drift, so the property holds but the assertion does not exist. | Add the gate per solver family and per script, or correct the sentence. |
| P1-4 | `bench_pareto_burg_resolvent_directed_5llm.py:151-164, 173-175`; FINDINGS L35 | The directed-link block uses raw links and bypasses the fail-closed banlist: 766 of 2,288 out-edges (33.5%) would be dropped by `tokenize_wiki_fail_closed`, 349 of them from held-out rows (e.g. "Pascal Quignard" → "France", object "French"). Row isolation is intact. "3,853 edges" matches no count I can recompute (2,288 out, 2,042 in, 4,330 total, 1,216 train–train). 85% of held-out rows have no out-link, so the 41.2% comes mostly from the `K_wk @ K_wd` term. | Apply the fail-closed predicate to links; save edge counts; reword. |
| P1-5 | FINDINGS L34; `bench_pareto_burg_resolvent_directed_5llm.py:293-343` | "New peak" claims are within noise and chosen after the fact from 26 configurations on the evaluation pool (val 241 and test 388 merged). 60.3% vs 59.9% is about 2 entities per LLM, against an SE near 1.9 pp. The Top-1 high is attributed to `tikh_resolvent_d=1.0` (0.1736), but `tikh_nys_t=0.0` is higher (0.1742). | Select on val, report on test with paired cluster CIs; state "full-rank families tie at 58–60%". |
| P1-6 | `bench_adiabatic_ablation_5seed.py:268-270`; FINDINGS L43 | "2× faster than eigh (0.325 s vs 0.655 s)" excludes the per-step `water_filling_diagnostics` call, a full `eigvalsh`, which sits outside the timer. I measured 0.22 s per call, which makes the true ratio about 1.2×. | Time it inside the step. |
| P1-7 | FINDINGS L44, L109; `results_adiabatic_gauge_tracking_5llm.json` | Regime B is reported selectively. The frozen baseline (59.65%) beats both adaptive methods from s=0.60 on, by 14.3 pp at s=0.90. BurgODE loses to the stitched eigh on 4 of 8 steps; the after-t0 means are 56.16 vs 56.06. "Half the runtime" quotes the last step only (means 0.40 s vs 0.68 s; 0.623 s vs 0.655 s in the 5-seed run). | Report the full table and the means. |
| P1-8 | FINDINGS L42, L79, L101–106; `bench_pareto_burg_resolvent_directed_5llm.py:376`; `bench_adiabatic_ablation_5seed.py:326-333` | Numbers with no JSON backing: all "5/5 seeds" statements (per-seed values are not saved; my re-run confirms them), `102.3` and `-3.704` (hardcoded print literals), `3,853`, and the `0.80 / 0.98 / 0.00` response values at L53. | Persist per-seed and per-entity arrays; compute or delete the literals. |

## P2 findings

| ID | Where | Finding | Fix |
|---|---|---|---|
| P2-1 | FINDINGS L109 | Mean `frame_cos` is 0.0294 in the JSON, 0.0295 in the text. | Correct. |
| P2-2 | FINDINGS L53 | "1.2%–18.8%": the minimum is 1.1% (0.0111), as the table itself shows. | Correct. |
| P2-3 | FINDINGS L129–130 | "4.7–5×" and "6×" do not hold in the m=16 column (1.9× and 2.7×). | Scope the annotation. |
| P2-4 | FINDINGS L101–106; ablation JSON L121-130 | `p = 0.0001` is the 1/(10000+1) floor. The nematic-vs-Burg line has no p; the JSON's one-sided value is 0.9912 in the opposite direction. | Report "≤ 1e-4" and a two-sided p. |
| P2-5 | `bench_adiabatic_ablation_5seed.py:193-194`; `bench_adiabatic_gauge_tracking_5llm.py:315-316` | The streaming vocabulary is built over train and held-out: 67,845 of 183,556 wiki tokens are held-out-only and only 16,131 ever enter the kernel. This is not a leak (IDF and vocabulary are train-only downstream; effective reveal at 30% is 29.7–31.3%), but the reveal order depends on held-out tokens. | Build from train rows. |
| P2-6 | `bench_adiabatic_ablation_5seed.py:244-245, 232-234, 62-85` | Arm asymmetries: nematic anchors start from leave-one-out query coordinates, not the train equilibrium; nematic `R_0` is fit on random-init, 200-step embeddings and scored on warm-start, 40-step ones; Burg uses 150 then 40 query steps; the nematic step has no step cap. | Return `Z_tr` from the solver; use one insertion routine. |
| P2-7 | `zero_nn_platonic_plm/build_e6_v4_manifolds.py:162-189` | The nematic solver behind the 60.3% row is not converged: it hits the 350-step cap with max step 1.06e-3 against tol 1e-4. Its query loop stops on a global max over all rows, a latent inter-query coupling (inactive here because it always runs all 200 steps). | Report convergence; stop per row. |
| P2-8 | `zero_nn/burg_resolvent.py:110-117` | The docstring's "strictly full-rank, infinite logarithmic barrier" is false with `eps > 0`. Participation ratio is 3.7 at α=0.25 and 11.1 at α=0.5; those rows are omitted from the FINDINGS table. | Correct the docstring; show the rows. |
| P2-9 | `zero_nn/burg_resolvent.py:296-306, 333-342` | No deterministic eigenvector sign convention. Sign-fixing alone lifts fresh eigh only from 2.4% to 10.0%, so that baseline is at chance by construction and "+54.43 pp" (L42) is not informative. `max(lam,0)+eta` would mix sign-inconsistent modes if `dim` exceeded the 339 positive eigenvalues. | Add a sign convention; guard `dim`; drop the headline. |
| P2-10 | `zero_nn/burg_resolvent.py:59-64` | `gamma_nys` sums all positive non-trivial eigenvalues (45.39), while a D=256 embedding carries only the top 256 (44.25); the "exact" match is approximate. | Say so, or restrict the sum. |
| P2-11 | `zero_nn/causal_nematic.py:66-67, 120-125` | `causal_nematic_lohe_rollout` silently upcasts float32 to float64, while the Sherman–Morrison rollout preserves dtype. The mode branch is inside the token loop. | Preserve dtype; hoist the branch. |
| P2-12 | `zero_nn/causal_nematic.py:114-128`; FINDINGS L48–51 | The "exact" invariants are FP64, T=64, isotropic data only. In FP32 I measured inverse drift of 3.7e-5 (T=128) to 2.7e-4 (T=2048) and Huber tangent-force error of 4e-6 to 3e-5 (median); the Huber raw force is about 15× radial. `0.00e+00` for the determinant lemma is rounding luck (1 ulp ≈ 7e-15). | Add an FP32 accuracy test; report "< 1e-14". |
| P2-13 | FINDINGS L54 | "Exact scaling requirement ε₀ ∝ T" rests on four configurations with γ and ε₀ varied together. The one clean pair (γ=8, ε₀=40 vs 120) is mixed. | Run a full grid. |
| P2-14 | Both result sets | Not bitwise reproducible: my re-run gave Burg 56.85 ± 0.67 (JSON 56.84 ± 0.66) and p = 0.0031 (JSON 0.0037). Timings are single-shot, taken while other benches ran; two equal-cost Huber configurations took 2.79 s and 4.35 s. | Pin threads; repeat timings. |
| P2-15 | FINDINGS L24, L138 | The header says the Lean identities are verified in `CausalBurgShermanMorrison.lean`; §4 says pending. The file is untracked (0 `sorry` by grep, build not run). The `zero_nn` changes and tests are also uncommitted. | Commit; align the header with §4. |
| P2-16 | FINDINGS L22–54 | "Breakthrough", "Shatters", "Superpower", "proving", "cheating" (the refit uses train anchors only) and "Zero Hype" do not match an exploratory tier. | Neutral wording. |

## What held up

- **Table fidelity.** All cells in the Pillar 1, 2 and 3 tables match the JSONs to the displayed precision.
- **Leakage.** No path from held-out activations into any fit:
  - the banlist uses train objects only (`run_e6_step0_forensics.py:137-148`);
  - vocabulary and IDF are train-only, with no held-out-to-held-out edges (`build_e6_v4_manifolds.py:69-116`);
  - Procrustes, centring and stitching use train rows only;
  - `R_0` is fit on `Z0[:n_tr]` and `H[:n_tr]` at 30%;
  - subjects are disjoint (0 of 629 held-out also in train).
- **Reproduction.** The 5-seed means and paired tests reproduce (within P2-14); every "5/5 seeds" statement is true.
- **Chained stitch.** Stitching to the previous stitched frame rather than `Z0` costs only +0.34 pp (not significant).
- **Pillar 3.** Strict causality holds by construction and by the perturbation test; the Burg small-ridge failure on MQAR is real.

## Unrelated

`experiments/zero_nn_e7_frontier/FABLE_AUDIT_OVERNIGHT_EMPIRICAL_2026-11-29.md` currently holds only a CLI warning that your sign-in ends between 2026-12-03 and 2026-12-06. Unattended jobs after that date will fail until you run `claude auth login` or `claude setup-token`.
