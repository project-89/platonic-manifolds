# Pre-Registration: `EXP-NEXT-18` (`CONV-024`, `v1.1.0`)

**Title:** *Causal Emergence of `C5` Self-Access via Reflexive `SO(12)` Self-Monitoring, Pure-Physics `O(256)` Autoregressive Multi-Token `50,257`-Word Speech, and Curvature-Preserving Homothety `C3'` Calibration in a Living Oscillator Mind*

- **Date:** `2026-12-02` *(v1.1.0 pre-run revision incorporating all 17 findings from Cold Pre-Run Adversarial Audit Round 1)*
- **Repository:** `project-89/platonic-manifolds` (`zero_nn v0.13.0`, pure NumPy + SciPy; zero neural networks, zero backpropagation, zero SGD, zero ML imports)
- **Read-Only Oscillator Body:** `../foundation/experiments/lm_core/organism/studies/d433_stage_s1b_s2_metriplectic_dual_task_nonabelian/d433_body.py` (`LivingMindS2Body`, `MetriplecticGaugeWire`, strictly read-only import; `zero_writes_to_foundation == True`; full 1,612-line AST zero-`argmax` audit plus all physical helper callees)
- **Parent Results Built Upon:** `EXP-NEXT-17` (`CONV-023`, `8/9` Holm-3 PASS + honest null on `H3c` `C5-T0 dR2 = -0.0345 [2/0/18]`; `Random_Haar` 4-probe ungrounded spoofing; `C3'` curvature ruler withheld under `center_renorm`)

---

## 1. Scientific Motivation & Pure-Physics Symmetry Principle

`EXP-NEXT-17` proved that transplanting a passive non-Abelian reasoning organ into `LivingMindS2Body` creates grounded `50,257`-word world prediction (`H3a`, `1.2921` nats) and genuine non-Abelian gauge holonomy with loop closure (`H3b`, `G_hol = 2.8860`, closure `0.9588`), **but zero unique `C5` self-access (`H3c`: `dR2 = -0.0345`, `0/20` folds passing `pass_a`)**.

### 1.1 Zero-Mean Group Orbit Symmetry Principle
On a zero-mean centered finite-group orbit ($\sum_{s} z_s = 0$, enforced via `center_group_orbit_fiber`), any isotropic radial angular perturbation $z_p = \cos\theta\, z_0 + \sin\theta\, \epsilon_\perp$ ($\epsilon_\perp \perp z_0$) satisfies:
$$\mathrm{Cov}\!\big(w^\top z_p,\; f(\theta)\big) \;=\; \mathbb{E}\!\big[f(\theta)\cos\theta\, \mathbb{E}[w^\top z_0]\big] \;=\; 0 \quad \forall\, w \in \mathbb{R}^{d}.$$
Hence a **passive feed-forward world organ** has mathematically zero linear self-access to its own internal strain or prediction uncertainty, because sharpness / attractor alignment is a **nonlinear (radial/Boltzmann) invariant**.

### 1.2 Unified `SO(32)_world ⊕ SO(12)_self ⊕ I_20 ⊂ SO(64)` Reflexive Living Mind
We partition `LivingMindS2Body`'s `64D` ambient state into two strictly orthogonal special-orthogonal sectors riding jointly inside the same coupled-oscillator fast memory bank (`present_and_learn` + `query_recall` with `2` orthogonal burn-in anchors):
1. **`WORLD` Sector (`dims 0..31`, `SO(32)`):** Parity-padded isometric embedding `O(16) ↪ SO(32)` of unsupervisedly discovered $D_4$ prose operators (`CC_dirJW_p0.5` on `25%`-noisy `90%`-filler prose streams; exact `||R^T R - I|| < 1e-13`, `det = +1`, `Noether < 1e-13`).
2. **`SELF` Sector (`dims 32..43`, `SO(12)`):** Full-rank `SO(12)` reflexive oscillator sector initialized at `w_coh = 0.62` in Plane 0 (`e_clear, e_strain`) and `sqrt(1 - w_coh^2) ≈ 0.785` across `5` orthogonal autonomous `SO(2)` clock planes (`omega_k = 0.11 + 0.037 k`), balancing `C5(a)` linear detectability against full-rank `SO(12)` covariance for `C5(b)` steering (`dims 44..63` zero-padded). At every living step `t`:
   - The body stores `z_store = [zw_pert, z_self_prev, 0_20] / sqrt(2)` via `present_and_learn` and recalls `(zw_rec, z_self_rec_prev)` via physical `C0` `query_recall` (`n_steps = 90, gap_steps = 24`, `2` orthogonal burn-in anchors).
   - From `zw_rec` alone (ZERO ground-truth labels, ZERO `argmax`, ZERO `max`), the organism evaluates smooth intrinsic Boltzmann alignment energy onto its own internal attractor prototypes:
     $$E_{\text{coh}}(z_w) = \frac{\sum_{k=1}^{8} e^{\beta_c \langle z_w, p_k \rangle} \langle z_w, p_k \rangle}{\sum_{k=1}^{8} e^{\beta_c \langle z_w, p_k \rangle}}, \qquad \beta_c = 12.0.$$
   - Reading its own prior metacognitive angle $\phi_{\text{prev}} = \mathrm{atan2}(\langle e_{\text{strain}}, z_{\text{self,rec,prev}}\rangle, \langle e_{\text{clear}}, z_{\text{self,rec,prev}}\rangle)$ directly from the recalled oscillator state (zero hidden Python state variable), the organism advances `z_self` via an **exact `SO(12)` block-Givens rotation** `R_self(Δφ, ω_bg) ∈ SO(12)` (`det = +1`, `orth < 1e-13`, `Noether < 1e-13`, `coh_high = 0.99, coh_span = 0.50, alpha_ema = 0.75`).
   - In closed-loop motor mode (Family 1 and live `C5(b)` causal steering in Family 2), when the exact parameter-free symmetric inner-product boundary `<e_clear - e_strain, z_self(t)> < 0.0` (i.e., `z_self` is closer to `e_strain` than to `e_clear`) fires, the organism causally triggers zero-`argmax` physical `C0` internal self-cleanup (`physical_c0_internal_cleanup` via the exact polar-hemisphere key lift `k(z) = (z_world ⊕ e_pole) / sqrt(2)`, eliminating nematic even-power sign ambiguity on zero-mean antipodal orbits) to snap `wire.z_work` back onto its crisp internal attractor basin.

### 1.3 Pure-Physics `O(256)` Autoregressive Multi-Token `50,257`-Word Mouth (100% Live Episodes)
Replacing per-slot linear projections with a single-equation Wave-14-shrunk `O(256)` Polar Procrustes autoregressive fiber over the full `50,257`-word Coherence Capital English atlas `Z_cc`:
$$h_0 = \mathrm{unit}\!\big(P_0 z_{\text{thought}} + \alpha_{\text{iso}} Q_{\text{iso}} z_{\text{thought}}\big), \qquad h_{j+1} = \mathrm{unit}\!\big(R_{w_j} h_j\big), \qquad R_{w_j} \in O(256),$$
fitted strictly on **real live `LivingMindS2Body` training episodes** (`6` episodes × `60` steps/fold, excluding `COMP_HELDOUT_TUPLES`), with **identical Wave-14 shrinkage (`shrink_lambda = 0.15`)** on BOTH the non-Abelian `O(256)` arm and the matched commuting `Abelian_SO2_128` control, scoring all `50,257` English words at every token step until natural `<EOS>` (`' .'`) termination (`"clear/unsure <dir> side <up/down> ."`), and evaluated on ALL `240` **real live unseen `LivingMindS2Body` Family 1 steps/fold** partitioned into seen vs. strictly held-out unseen compositional tuples (zero synthetic training draws, zero synthetic test draws, zero discarded live states).

### 1.4 Curvature-Preserving Homothety `C3'` Curvature Ruler
Replacing `center_renorm` (per-point radial sphere projection, which extrinsically bends flat planes/cylinders onto curved spherical patches and forced `C3'` to be withheld in `EXP-NEXT-17` / `GoC v3.1`) with global isotropic similarity normalization (`global_homothety_norm(X) = (X - μ) / rms(||X - μ||)`) + signed positively-oriented Gauss–Bonnet triangle holonomy (`k_nn = 18`), preserving exact intrinsic flatness ($K = 0$) on `plane_R2`, `cylinder`, and `clifford_T2` while recovering unit Gaussian curvature ($K \approx +1$) on `sphere_S2` and $K < 0$ on hyperbolic saddles.

---

## 2. Cryptographic Seed Discipline & Strict Blindness

- **Keyed SHA-256 `SeedLedger`:** Every RNG draw derives from `derive_seed(mode_tag, *parts) ∈ [100_000, 2^31 - 1]` with **zero additive integer offsets** (including every per-step `C0` cleanup call `ledger.get("fam1_cu", fold_idx, an, ep_i, t)`, `ledger.get("o256_tr_cu", fold_idx, ep_i, t)`, and `ledger.get("fam2_c5b_cu", fold_idx, an, ep_i, t)`).
- **Disjoint Namespaces:**
  - `dry_run_v18` (`--dry-run`, `2` folds, smoke verification only; tracked under `receipts/`).
  - `confirmatory_20fold_v18` (`--confirmatory`, `20` strictly blind folds; single confirmatory execution at locked clean git commit).
- **Machine-Checked 100% Runtime Coverage & Cross-Experiment Disjointness:** `verify_seed_disjointness()` enumerates **100%** of `EXP-NEXT-18` runtime seed keys across all pre-flight rulers, folds, auxiliary episodes, per-step cleanups, and Wilcoxon tests (`> 30,000` confirmatory seeds), verifies `0` overlap between `dry_run_v18` and `confirmatory_20fold_v18`, verifies `0` overlap against the **actual `EXP-NEXT-17` seed sets** (`dry_run_v21` + `confirmatory_v21` imported directly from `bench_exp_next_17_mouth_and_goc.py`, `8,636` seeds), AND asserts at end-of-run that `set(ledger.used.keys())` is a strict subset of the enumerated mode seed set (`0` unenumerated draws).

---

## 3. Pre-Flight Calibration Rulers (`5 / 5` Mandatory Gate)

Before running any confirmatory fold, all `5` GoC rulers must pass in matched ambient dimensions:
1. **`C1'` (`dim=64, n_pool=360, n_sub=52, n_rep=5, n_null=15, min_pass=3`):** Planted circle positive passes (`n_exceeds >= 3/5`, `pass == True`) vs. power-law Gaussian negative rejected (`n_exceeds < 3/5`, `pass == False`).
2. **`C2` (`dim=64`):** Periodic cycle (`pass=True`) vs. frozen + `1e-15` roundoff (`0` returning segments, `pass=False`).
3. **`C3a` (`dim=3` exact $\pi/2$ octant + `dim=50257` thin-QR):** Curved Fisher octant (`D=3 > 1.0 rad`, `D=50257 > 1e-3 rad`) vs. flat great-circle arc (`D=3 < 1e-4 rad`, `D=50257 < 1e-6 rad`).
4. **`C3'_intrinsic` (Signed Gauss–Bonnet Homothety Curvature, `dim=64, n_pts=360, noise=0.01, k_nn=18, max_tri=1500`):** `sphere_S2` (`K_hat >= 0.65` & `spearman >= 0.55`) vs. `plane_R2`, `cylinder`, `clifford_T2` (`|K_hat| < 0.35` & `spearman < 0.40`).
5. **`C5` (`dim_own=12, dim_other=64, 6 eps × 60 steps, lags=6, n_perm=25`):** Planted unique variance (`pass_a=True, dR2 >= 0.15`) vs. decoupled negative (`pass_a=False, dR2 < 0.05`).

---

## 4. Five Matched Living-Mind Arms (+ `Before_Empty` Structural Control in Family 3)

| Arm | `WORLD` (`SO(32)`) | `SELF` (`SO(12)`) | Motor Coupling (Fam 1 / Live `C5(b)`) |
|---|---|---|---|
| `Reflexive_Closed_Loop` | Unsupervised $D_4$ `O(16) ↪ SO(32)` | Live label-free `E_coh` Plane 0 + `SO(2)^5` clock | Active (`conf_sig < 0.0` triggers live `C0` repair) |
| `Passive_Open_Loop` | Unsupervised $D_4$ `O(16) ↪ SO(32)` | Plane 0 frozen (`Δφ = 0`) + matched `SO(2)^5` clock | Disconnected (`0` cleanups; open-loop control) |
| `Sham_Feedback` | Unsupervised $D_4$ `O(16) ↪ SO(32)` | Live Plane 0 driven by circularly shifted episode `(ep+1)%E` + `SO(2)^5` clock | Active (exact budget-matched `C0` repair count) |
| `Abelian_Reflexive` | Fitted commuting `SO(2)^8` | Live label-free `E_coh` Plane 0 + `SO(2)^5` clock | Active |
| `Random_Haar_Reflexive` | Random Haar `SO(32)` | Live label-free `E_coh` Plane 0 + `SO(2)^5` clock | Active |
| `Before_Empty` *(Fam 3)* | Identity (`R = I`) | Frozen Plane 0 + `SO(2)^5` clock | Disconnected |

---

## 5. Nine Strictly Falsifiable Directional Holm-3 Hypotheses (`3` Families × `3`, `α = 0.05`)

Every hypothesis uses exact paired sign-flip Wilcoxon tests across all `20` blind folds with Intersection-Union Testing (`IUT`: `p_eff = max_j p_j`, `favorable_direction = all_j favorable_j`) and Holm–Bonferroni correction within each 3-hypothesis family (`p_holm < 0.05` AND `favorable_direction == True`, matching `exp15.apply_holm_directional`).

### Family 1 — Closed-Loop Adaptive Self-Repair, Label-Free Metacognition & 100%-Live Pure `O(256)` Multi-Token `50,257`-Word Speech
*(Strictly blind `20` folds × `4` living `60`-step episodes/fold = `4,800` living steps/arm, cumulative endogenous drift `0.65 zw_cur + 0.35 zw_pert`, hidden-Markov stress `Calm 2°–6°` vs. `Strained 42°–56°`, `p_flip = 0.08`, independent of external prose; per-arm train-only affine `50K` Mouths).*
- **`H1a` (Adaptive Self-Repair Beats Equal-Budget `Sham` & `Passive`):** `Reflexive_Closed_Loop` beats `Passive_Open_Loop`, budget-matched `Sham_Feedback`, `Abelian_Reflexive`, and `Random_Haar_Reflexive` on **both** spoken `50,257`-word direction exact accuracy AND negative spoken `50K` surprisal (`-surp`, lower surprisal better) (IUT).
- **`H1b` (Label-Free Metacognitive High-Error AUROC):** Using ONLY `-conf_sig = -<e_clear - e_strain, z_self>` (zero ground-truth labels) scored via float64-ULP-tolerant `compute_auroc_exact(tie_tol=1e-12)`, `Reflexive_Closed_Loop` predicts above-median ground-truth `50K` raw prediction surprisal (`y = surp_raw > median(surp_raw)`) with strictly higher AUROC than `0.50` chance, `Sham_Feedback`, `Abelian_Reflexive`, and `Random_Haar_Reflexive` (IUT; `Passive_Open_Loop` reported as exact `0.5000` structural control).
- **`H1c` (100%-Live Zero-Candidate `O(256)` Autoregressive Multi-Token `50,257`-Word Speech):** Holding out `4` unseen `(conf, dir, side)` compositional tuples (`(clear, North, down)`, `(clear, South, up)`, `(unsure, East, up)`, `(unsure, West, down)`) from live training episodes (`6` real `LivingMindS2Body` episodes/fold), pure `O(256)` Polar Procrustes (`shrink_lambda = 0.15`, scoring all `50,257` words per token until `' .'`, zero slot matrices) beats matched-shrinkage commuting `Abelian_SO2_128` (`shrink_lambda = 0.15`) on **both** (i) real live unseen `LivingMindS2Body` Family 1 states belonging to seen tuples AND (ii) real live unseen `LivingMindS2Body` Family 1 states belonging to strictly held-out unseen compositional tuples (`5`-token exact match, IUT; `Static_Anchor_RI` reported as structural control).

### Family 2 — Controlled Non-Tautological `C5` Self-Access & Genuine Live Out-of-Fold Closed-Loop `C5(b)` `SELF`-Only Behavioral Steering
*(Strictly blind `20` folds × `6` living `60`-step episodes/fold = `7,200` living steps/arm, real `LivingMindS2Body` `present_and_learn` + `query_recall`, centered $D_4$ orbit `||mean(Z_f)|| < 1e-4`, per-arm train-only affine `50K` Mouths, matched observation pass eliminating the Good Regulator Paradox; hidden-Markov endogenous strain `Calm 2°–6°` vs. `Strained 50°–64°`, `p_flip = 0.08`, strictly independent of `OTHER_t`).*
- **`H2a` (Canonical `EXP-NEXT-17` Active `44D` `C5-T0` Closure):** On `OWN_ACTIVE = 44D [WORLD_32 ⊕ SELF_12]` beyond `OTHER_ext (32D) + AR (6)` predicting ground-truth `50K` surprisal `Y_now(t)`, `Reflexive_Closed_Loop` achieves `c5_active44_dr2 > 0` AND beats `Passive_Open_Loop`, `Sham_Feedback`, `Abelian_Reflexive`, and `Random_Haar_Reflexive` (IUT).
- **`H2b` (Strictly Conditional `SELF`-Beyond-`WORLD` `C5` Self-Access):** Conditioning on `WORLD (32D) + OTHER_ext (32D) + AR (6)`, `Reflexive_Closed_Loop`'s `SO(12)` `SELF` sector achieves `dR2_cond > 0` AND beats `Passive_Open_Loop`, `Sham_Feedback`, `Abelian_Reflexive`, and `Random_Haar_Reflexive` (IUT). *(Strictly lag-1 future `COND FUT` `Y(t+1)` reported candidly as secondary diagnostic.)*
- **`H2c` (Genuine Live Out-of-Fold Closed-Loop `C5(b)` Causal `SELF`-Only Behavioral Steering):** Using `3`-fold episode-grouped out-of-fold CV (`4` train eps -> `2` held-out test eps, covering all `6` episodes on strided steps `t = 0, 2, ..., 58` = `180` held-out steps/arm), fit `w_self` blindly via `svd_ridge_gcv_fit_predict(SELF_tr, Y_raw_tr)` (never touching `e_clear`, `e_strain`, or cleaned states). On held-out steps, freeze `z_world(t)` bit-for-bit identically, steer ONLY `z_self(t)` (`±1.5 SD` on $S^{11}$) through the organism's actual parameter-free `< 0.0` motor gate triggering live `LivingMindS2Body` `physical_c0_internal_cleanup`, and measure the resulting downstream **`50,257`-word ground-truth direction surprisal shift** `|mean(surp_50k(+)) - mean(surp_50k(-))|` (nats) minus the mean shift of `16` distribution-matched null Ridge directions fitted identically on episode-circularly-shifted `Y_perm` (guaranteeing exact zero-mean exchangeability on `Sham_Feedback`, zero hardcoded `e_diff_self` in evaluation metric, zero sigmoid saturation). `Reflexive_Closed_Loop`'s excess downstream `50K` surprisal steering (`c5b_excess`) is strictly `> 0` AND beats all active-gate comparators (`Sham_Feedback`, `Abelian_Reflexive`, `Random_Haar_Reflexive`, IUT; open-loop `Passive_Open_Loop = 0.0` reported separately as structural control).

### Family 3 — Full Co-Gated `GoC` (`C1'–C5` + Calibrated `C3'_intrinsic`) & Anti-Spoofing Verification
*(Evaluated directly on Family 2's `7,200` living steps/arm + matched `Before_Empty` arm across all `20` blind folds).*
- **`H3a` (Zero Cross-Sector Interference on `C3b` Non-Abelian Holonomy & Closure):** `Reflexive_Closed_Loop` beats chaotic `Random_Haar_Reflexive` on both `G_hol` and `identity_loop_closure` (IUT) while achieving mean identity-loop closure `>= 0.90` (`Abelian` and `Before_Empty` algebraic `G_hol = 0.0` reported separately).
- **`H3b` (Full-`50,257`-Word Grounding Preservation):** `Reflexive_Closed_Loop` achieves strictly lower full-`50K` surprisal (higher `-surp`) than `Abelian_Reflexive`, `Random_Haar_Reflexive`, and `Before_Empty` (IUT).
- **`H3c` (Composite Co-Gated Anti-Spoofing Index `I_cogated`):** Defining the parameter-free composite co-gating verifier `I_cogated = max(0, dR2_cond) * G_hol * mean_true_prob_50k` (explicitly combining the three orthogonal requirements: conditional self-access × non-Abelian loop closure × full-`50K` grounding), `Reflexive_Closed_Loop` beats `0.0` AND all non-algebraically-zero active controls (`Passive_Open_Loop`, `Sham_Feedback`, `Random_Haar_Reflexive`, IUT; algebraically-zero `Abelian_Reflexive` and `Before_Empty` `G_hol = 0.0` reported separately for consistency with `H3a`/`H2c`). *Calibrated `C3'_intrinsic` (`K_hat`, `spearman`), `C1'`, `C2`, `C3a`, `C4`, and `COND FUT` (`Y(t+1)`) are reported neutrally across all arms.*

---

## 6. Mandatory Audits (`21 / 21` Hard Pass Gate)
1. `zero_ml_imports`
2. `git_clean_platonic_manifolds` (in `--confirmatory` mode)
3. `seed_disjointness_and_100pct_runtime_ledger_coverage_verified`
4. `all_upstream_sha_locks_verified`
5. `zero_writes_to_foundation`
6. `zero_argmax_in_physical_coherence_c0_cleanup_helpers_and_d433_full_file_ast`
7. `all_5_of_5_calibration_rulers_passed` (including NEW `C3'_intrinsic` at `k_nn = 18`!)
8. `world_so32_orth_err_lt_1e13`
9. `world_so32_det_err_lt_1e13`
10. `self_so12_orth_err_lt_1e13`
11. `self_so12_det_err_lt_1e13`
12. `noether_norm_err_lt_1e13`
13. `world_abelian_comm_lt_1e13_and_o256_lt_1e12`
14. `centered_orbit_mean_norm_lt_1e4`
15. `o256_mouth_orth_err_lt_1e12`
16. `fam1_recall_single_lit_ge_099`
17. `fam1_cleanup_single_lit_ge_099`
18. `fam1_sham_cleanup_budget_matched_within_5pct`
19. `fam2_recall_single_lit_ge_099`
20. `all_auxiliary_oscillator_single_lit_ge_099` *(covering `train_mouth`, `o256_train`, `fam2_c5b_cleanup`, and `fam3_c4` perturbations — 100% of every `LivingMindS2Body` call in the entire benchmark!)*
21. `full_50257_vocab_measured_across_all_3_families`
