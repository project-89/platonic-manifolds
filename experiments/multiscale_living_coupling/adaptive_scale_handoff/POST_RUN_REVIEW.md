# Post-Run Independent Scientific Audit Ledger — Experiment MS-1 (`adaptive_scale_handoff`)

- **Post-Run Independent Auditor:** Astra (`codex / gpt-6.3-astra`, `reasoningEffort: high`)
- **Audit Thread:** [MS-1 Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Afb937f93-8fe2-4518-a0a9-8d33ada66d96%3Adelegate-task%3Ams1-postrun-audit-astra)
- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS` (`0 P0 / 0 P1 / 0 P2`)**
- **Promoted Evidence Tier:** **`MEASURED (Audited)`** (`PASS: 4/4 strict gates, 44/44 checks, 11/11 Holm-Bonferroni tests`) across `69` unseen sealed worlds + `1` formal spot panel (`70` evaluations); immutable `summary.json` retains its original pre-audit evidence label. Formal companion `AdaptiveScaleHandoff.lean` retains **`PROVEN (Lean 4)`** (`12/12` declarations, `0 sorry`, standard axioms only) separately under its stated premises.

---

## 1. Verified Git Chain & Immutable SHA-256 Receipts

| Artifact | Commit / Verified SHA-256 |
|---|---|
| Branch | `research/ms1-adaptive-scale-handoff` |
| `PIN` commit (Astra R3 `APPROVED FOR PIN` `0/0/0`) | `affb68d83b9197ccdb54a5e7601f7625881e5df1` |
| `ARCHIVE` commit (`ARCHIVE^ == PIN`, 4 receipt files only) | `8161b5c2b0dd1df8b02123ca2d120eca94380dad` |
| `foundation` submodule HEAD (clean) | `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` |
| `pre_run_bundle_sha256` (12 locked files) | `25b520ef6323cc2a22cd07599590f93f7ea7eb242bf949d1c44df760f014a1ba` |
| `AdaptiveScaleHandoff.lean` | `ee481599fce85b5afa84fcfa91d095bb88ca591a1ea4fba99e70f788b5cada8e` |
| `results/.../summary.json` | `8f3528a07cb86848bc155a38bfc18908e80ea550bc8e1112fad279ddd6185a4f` |
| `results/.../per_world.jsonl` | `e072d0c2f7d86c269b89a43e6bf5dfe48a68bd5e41810b78cb3c9ff101cbf14e` |
| `results/.../raw_arrays.npz` | `dbd4ec5a964ab8e84f0310c64d90fe1f40e0b3d5843a652755cf0a5e37d5027e` |
| `results/.../receipts.sha256` | `1926545e7b67e08c412e05319b4b540cb568cf3d765dd0fecceef3e379663f10` |

### Complete Review & Replay Lineage
- Pre-Run Round 1: [MS-1 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Aa140391d-f701-419f-a769-8655b64b7d6d%3Adelegate-task%3Ams1-prerun-review-r1-astra) (`REVISE BEFORE PIN`, `1 P0 / 8 P1 / 5 P2`)
- Pre-Run Round 2: [MS-1 Pre-Run Adversarial Review (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A11ff1ff1-bac5-4251-bd2f-d00a3347415c%3Adelegate-task%3Ams1-prerun-review-r2-astra) (`REVISE BEFORE PIN`, `0 P0 / 3 P1 / 2 P2`)
- Pre-Run Round 3: [MS-1 Pre-Run Adversarial Review (Round 3, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Afb937f93-8fe2-4518-a0a9-8d33ada66d96%3Adelegate-task%3Ams1-prerun-review-r3-astra) (`APPROVED FOR PIN`, `0 P0 / 0 P1 / 0 P2`)
- Author full deterministic replays: `BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)` under `python3 -B -O` (`81.78s`) and `python3 -B` (`82.87s`).
- Independent Astra full replay & clean-room audit: `BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)` (`97.57s`), `300/300` finite NPZ arrays (`129,480` values), `44/44` checks and `11/11` Holm-Bonferroni sign tests independently recomputed without importing experiment modules, `12/12` Lean declarations (`-B` & `-B -O`), `6/6` unit tests (`-B` & `-B -O`), `0` path leaks, `0` `__pycache__`.

---

## 2. Clean-Room Audited Results Summary (`4/4` Gates, `44/44` Checks)

| Gate | Scope | Checks | Key Audited Measurements |
|---|---|---:|---|
| Gate 1 | `1` formal spot panel + `3` autonomous living ODE scales (`N ∈ {16, 36, 64}`) | `12/12 PASS` | `work_auto = 0.0`; `k_min = 0.4156..0.5569 > 0` (zero clamps); `min_df >= 0.0269`; `bal_prod <= 7.20e-5`, `bal_quarter <= 4.46e-6`; RK2 ratio `0.1980..0.1988`; `restore_diff = 0.0`; all 10 Lean laws witnessed numerically |
| Gate 2 | `24` unseen coordinate-scrambled modular 2D lattices (`N = 144`, `9×` compression) + `25%` adversarial cross-links | `10/10 PASS` | `AUROC = 0.9900`, `adv_ratio = 0.0267` vs leaky `0.2822` & frozen `1.0312`; `ARI = 1.000` vs frozen `0.560` & coord `0.0002`; clean-twin forecast RMS `0.0503` vs leaky `0.2781`, frozen `0.8646`, coord `0.9775` (`24W/0L` all 3 Holm tests, `p_holm = 1.79e-7`) |
| Gate 3 | `24` unseen moving-defect worlds (`12` Peach–Koehler vortex pairs + `12` driven `2π` Josephson fluxons, `32×32`, `b = 4`) | `12/12 PASS` | Matched-event split-handoff RMS `0.0439` vs counterfactual rigid `0.1267` (`-65.4%`, `24W/0L`, `p_holm = 2.38e-7`); matched native endpoint RMS `0.1622` vs static `0.7249` & coarse `0.8757` (`24W/0L`) and rigid `0.1557`; living bond `K` err `0.0609` vs frozen `0.3380` (`24W/0L`); `max_kkt = 1.15e-15` vs rigid `min = 0.5343`; min individual-event live-bond XY saving `+0.2216` (mean `+1.4825`); `mean_active_dof = 0.4423`, `max_peak = 0.6484`; `mean_cfc = 3.333`, `min_dwell = 216`; `100%` endpoint winding retention on vortices & fluxons |
| Gate 4 | `18` unseen worlds × `6` Watts–Strogatz rewiring levels (`108` exact `1152`-edge graphs, `24×24`, `b = 4`) | `10/10 PASS` | Monotone dispersion `0.00505 → 0.04452`; post-probe active DOF `0.0625` (`p=0`) → `0.4517`/`0.4997` (`p=0.25`) → `0.9986`/`0.9956` (`p=1.00`); `uniform_coarse` error explodes `0.1314 → 0.4579` while adaptive errors drop to `0.0025`/`0.0068` (`18W/0L`, `p_holm = 1.53e-5` at `p = 0.25` and `p = 1.00`); zero silent failures (`max_world_err_sp = 0.1415`, `max_world_err_in = 0.1651 <= 0.22`) |

---

## 3. Mandatory Reporting Guardrails (From Independent Post-Run Audit)

Every summary, paper, dashboard, and board entry citing Experiment `MS-1` must preserve all seven guardrails:

1. **Immediate Handoff Superiority vs. Terminal Endpoint Relaxation (Gate 3):** Kirchhoff harmonic lifting cuts matched-event immediate split-handoff RMS by `65.4%` (`0.0439` vs. `0.1267`, `24W/0L`) and achieves `+0.2216` minimum (`+1.4825` mean) individual-event live-bond XY energy saving. However, under matched native endpoint evaluation at `t = T`, rigid lifting finished with slightly lower average endpoint RMS (`0.1557` vs. `0.1622`; fluxons `0.0501` vs. `0.0634`, vortices `0.2612` vs. `0.2611`; Kirchhoff won `7/24` independent native endpoints). Do not conflate immediate split-handoff accuracy with terminal endpoint superiority; overdamped parabolic relaxation attenuating initial split transients is consistent with this observation, not causally isolated by this experiment.
2. **Mathematical Boundary of the 2D Lifting Operator:** Lean Theorems 1–2 prove 1D equal-stiffness harmonic minimization and strict cosine superiority on `[-π/2, π/2]`. The implemented 2D lift minimizes a uniform-weight quadratic Dirichlet functional subject to exact arithmetic zero-mode conservation (`max_kkt = 1.15e-15`), with small nonzero circular-resultant round-trip discrepancy (`max = 0.00268 rad`); arithmetic mean conservation does not imply exact circular-resultant invariance or universal nonlinear XY optimality.
3. **Topology & Lifecycle Qualifications (Gate 3):** Endpoint winding retention was `100%` for `kirchhoff_living` on both vortices and fluxons (while `uniform_coarse` and `static_mask` both lost fluxon winding in `12/12` worlds while retaining vortex winding). Mean vortex-core error was `1.000` lattice spacing (satisfying `<= 1.00` inclusively, with individual worlds up to `1.5` spacings). Complete `Coarse -> Fine -> Coarse` lifecycles occurred in `15/24` worlds (mean `3.333` blocks), with `min_dwell = 216` steps under an explicit `8`-step refractory guard; continuous trajectory-wide topology conservation and universal per-world re-condensation are not claimed.
4. **Gate 2 Corruption Model & Partition Scope:** Both `living_clr` and `simple_leaky` achieved mean domain `ARI = 1.000` (vs. `frozen_k = 0.560`, `coord = 0.0002`); living `CliffordCLR`'s distinguishing advantage over `simple_leaky` is `10.6×` stronger frustrated cross-link starvation (`0.0267` vs. `0.2822`) driving `5.5×` lower clean-twin forecast RMS (`0.0503` vs. `0.2781`). Gate 2 supplies target cluster count `M = 16`, plants initially frustrated cross-links (`cos < 0.25`), and constructs the shared slow-mode probe from domain geometry; `simple_leaky` uses the same living coarse closure in Stage 3 to isolate its warm-up deficit.
5. **Gate 4 Post-Probe Active DOF Scope:** Gate 4 reports **post-probe active phase DOF fraction** following a `30`-step full-resolution diagnostic probe (plus a `90`-step warm-up for intrinsic partitioning). At `p = 1.00`, full fine fallback occurred in `17/18` spatial worlds and `11/18` intrinsic worlds. These measurements establish diagnostic fallback with bounded observed error, not end-to-end wall-clock speedup, memory reduction, or a universal expander-transition certificate.
6. **Distinct Governing Closures:** Exact autonomous Free-Capital ascent (`work_auto = 0`) applies to the microscopic autonomous ODE (Gate 1). Gate 2 uses direct bridge alignment `cos(ΔΘ)` and fixed initial `R_A^2`; Gates 3–4 use width-scaled wrapped interface alignment `cos(wrap(ΔΘ)/b_eff)`; Gate 3 evolves anisotropic internal stiffnesses under external Peierls flux / washboard drive; Gate 4 holds `j_int_ref` fixed under external multi-domain pinning.
7. **Finite-Size & Formal Scope:** All empirical conclusions apply to the pre-registered finite lattice sizes (`N ∈ {16..1024}`), seeds, drives, corruption distributions, and horizons. Lean's rewiring identity `R = 1 - p` governs a balanced rewired vertex subset (distinct from the simulator's edge-rewiring probability), and permutation equivariance of transported observables does not independently certify every implementation detail of greedy modularity agglomeration.
