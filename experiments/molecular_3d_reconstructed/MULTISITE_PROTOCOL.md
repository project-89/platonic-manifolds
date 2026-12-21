# M3D-24 (`multisite01`) — Preregistration Protocol: Scale-Invariant Living Multi-Site Discovery, Switching, Localization & Cross-Motif Isolation

- **Study ID:** `M3D-24` (`multisite01`)
- **Evidence Tier:** `HYPOTHESIS` (empirical ceiling: `PRELIMINARY / EXPLORATORY`; `PROVEN (Lean 4)` applies strictly to the `13/13` proved declarations in `lean/ScaleInvariantMultiSite.lean` under their stated mathematical premises)
- **Stage-1 Co-Design:** Independent read-only review by Codex / `gpt-6.3-astra` (`PROCEED WITH CORRECTIONS`; all 12 corrections incorporated verbatim prior to Commit 1 lock; thread `[Astra Stage-1 Co-Design Review for M3D-24 (multisite01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A92069c52-7e61-4244-9a0c-1bd4e13d7233%3Adelegate-task%3Am3d24-astra-stage1-codesign-001)`)
- **Formal Lean 4 Companion:** `experiments/molecular_3d_reconstructed/lean/ScaleInvariantMultiSite.lean` (`0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only; SHA-256 `e4efb1b120051ca0274a2e62a9ed9de683fd6413d01a5c3b151403cbefcf6763`)
- **Philosophy:** Zero neural networks and zero stereochemistry flags inside molecular feature extraction or living CLR coupling dynamics (`dK/dt ≠ 0`). External frozen neural 7B recipients (`Qwen/Qwen2.5-7B cut21`, `allenai/OLMo-2-1124-7B cut24`) are tested strictly via M3D-23's sealed molecule-independent dose-response curves (`G6`).

---

## 1. Scientific Questions & Resolution of M3D-23 Boundaries

M3D-23 (`ring3d01`, Commit `d95aac4`) passed `4/6` Holm-6 gates (`G2` unified normal-bundle cross-motif transfer `99.4%/100.0%`, `G3`/`G4` dual-7B steering, `G5` chiral Clifford generalization) while exposing two sharp mechanistic boundaries:
1. **Living CLR (`G6` honest null):** Unnormalized additive PRESS + constant richness stalled at `w_nb = 0.2022` because `PRESS = 7.94e-5` shrank the predictive gradient (`+3.416e-4`) down to exact cancellation with richness (`-3.415e-4`).
2. **Multi-site target-selection boundary:** On `42` multi-tuple pairs (`B_test_distractor`), blind equal averaging dropped individual accuracy to `61.9%`, while supplied-address querying hit `100.0%`.

M3D-24 tests four distinct, falsifiable physical questions:
- **Q1 (Scale-Invariant Living Multi-Axis Competition, `G1`):** When two orthogonal stereochemical axes coexist on every molecule (ring `cis/trans` and free acyclic chiral `R/S`) alongside competing geometric/nuisance channels, does **Relative-Floor Log-Mean-PRESS Conserved-Budget Living CLR (`dK/dt ≠ 0`)** autonomously discover an interior sparse support and beat static uniform, regularization-only, gamma-matched, LOO-CV, shared KTA, frozen-gradient shadow, sham, and matched-additive controls?
- **Q2 (Bidirectional Living Environmental Switching, `G2`):** Starting from an identical post-switch state with readout refitted at `t = 0` to the new environment's true calibration labels, does living CLR melt out of its prior stereochemical attractor (`Ring -> Chiral` and `Chiral -> Ring`) faster and more accurately than `wrong_env_frozen`, `switch_gamma_only`, `switch_shadow`, and `switch_sham`?
- **Q3 (Query-Free Simultaneous Multi-Site Recovery & Unlabeled Pair-Differential Localization, `G3` & `G4`):** Explicitly separating (a) **query-free simultaneous two-axis recovery** on heterogeneous `alkene + ring` molecules (`MM_hetero`, `G3`, with disagreement-state breakdown and local-plane baseline) from (b) **automorphism-safe unlabeled pair-differential site localization + signed orientation** on same-kind `di-ring / di-alkene` pairs (`MM_homo`, `G4`, verifying Lean Theorem 9's single-molecule symmetry obstruction and Theorem 10's localization margin)?
- **Q4 (Zero-Recalibration Cross-Motif Chiral-Distractor Isolation & Sealed-Curve Dual-7B Transfer, `G5` & `G6`):** Does an acyclic-only calibration (`AC`, zero ring chiral centers) isolate acyclic chirality against ring-embedded chiral distractors (`RC_test_chiral`, `G5`, beating M3D-22 pooled `Chiral_All`), and does the living-discovered multi-site ring readout transfer cleanly into M3D-23's sealed dual-7B dose-response curves (`G6`)?

---

## 2. Scale-Invariant Relative-Floor Log-Mean-PRESS Living CLR Law (`dK/dt ≠ 0`)

For `M` strictly distinct, anchor-active PSD channel kernels `K_1, ..., K_M` and thermal floor `B_0 = I`, with conserved weights `a_0 = 1`, `a_{1..M} = 1/M` (`∑_{ℓ=0}^M a_ℓ = 2`), amplitudes `x_ℓ > 0`, and budget `∑_{ℓ=0}^M a_ℓ x_ℓ = 2`:
$$M(x) = x_0 I + \sum_{c=1}^M a_c x_c K_c \succ 0, \qquad Q = M(x)^{-1}, \qquad P = Q - \frac{Q\mathbf{1}\mathbf{1}^\top Q}{\mathbf{1}^\top Q\mathbf{1}}.$$
For multi-output calibration targets `Y ∈ ℝ^{N × D}` partitioned into `G` connected structural components `g = 1..G` (every stereoisomer partner and `ECFP4 >= 0.40` neighbor inside one component `g`), define the exact refitted-intercept deleted-component residual `E_g = P_{gg}^{-1} (P Y)_g` (`ScaleInvariantMultiSite.lean` Thm 1), equal-component calibration variances `v_k > 0`,
$$L_k(x) = \frac{1}{G}\sum_{g=1}^G \frac{\|E_{g,k}\|_2^2}{|g|\,v_k}, \qquad L(x) = \frac{1}{D}\sum_{k=1}^D L_k(x), \qquad L_{\mathrm{ref}} = L(\mathbf{1}) > 0.$$
Define the **Relative-Floor Scale-Invariant Log-Mean-PRESS Coherence Capital** (eliminating the unfloored `u ↓ 0` rank-one singularity proved in Thm 4):
$$\mathcal{F}(x) = -\frac{1}{2}\log\!\left(\frac{L(x) + \epsilon L_{\mathrm{ref}}}{L_{\mathrm{ref}}}\right) + \eta_{\mathrm{rich}}\sum_{\ell=0}^M a_\ell \log x_\ell, \qquad \epsilon = 10^{-4},\quad \eta_{\mathrm{rich}} = \frac{1}{G}.$$
Exact analytical drives and conserved-budget Bessel-mobility CLR ODE (`R_0(u) = I_1(u)/I_0(u)`, `η_flow = 1.0`, `T = 128.0`):
$$c_\ell(x) = -\frac{\partial_\ell L(x)}{2 a_\ell (L(x) + \epsilon L_{\mathrm{ref}})} + \frac{\eta_{\mathrm{rich}}}{x_\ell}, \qquad \mu(x) = \frac{\sum_{\ell=0}^M a_\ell R_0(x_\ell) c_\ell(x)}{\sum_{\ell=0}^M a_\ell R_0(x_\ell)}, \qquad \dot{x}_\ell = R_0(x_\ell)(c_\ell(x) - \mu(x)).$$
Exact Lean 4 guarantees (`ScaleInvariantMultiSite.lean` Thms 1–8): scale invariance under `(L, L_ref) ↦ (κ L, κ L_ref)`, predictive capital upper bound `-(1/2) log ε`, unconditional strict positive interior lower bound `x_k(t) ≥ x_min > 0` along any ascending trajectory, `M(x(t)).PosDef`, corrected Euler laws `∑ a_ℓ x_ℓ c_ℓ^pred = 0` & `∑ a_ℓ x_ℓ c_ℓ = 2 η_rich`, budget conservation `d/dt(∑ a_ℓ x_ℓ) = 0`, and Lyapunov ascent `dF/dt = ∑ a_ℓ R_0(x_ℓ)(c_ℓ - μ)² ≥ 0`.

### Strict Numerical Certification (Zero Clipping / Zero Renormalization)
- Nominal explicit midpoint `256` steps and independent refined `512` steps on EVERY primary & switching trajectory (`65` uniformly spaced checkpoints `t = 0, 2, ..., 128` for `G2` switching).
- Deterministic step bisection up to `MAX_BISECT = 20` whenever any midpoint/endpoint `x_ℓ ≤ 1e-10`, budget residual `|∑ a_ℓ x_ℓ - 2| > 1e-11`, accepted-step capital drop `> 1e-12`, or `cond(M)` / `cond(P_{gg}) ≥ 1e12`.
- Refinement tolerances: `dx_inf ≤ 1e-4`, `dF ≤ 1e-7`, `dIntLoss ≤ 1e-5`. Any uncertified required trajectory invalidates its gate (`p = 1.0`).

---

## 3. Deduplicated Pure-Physics Channel Banks & Parity Controls

All features are computed purely from 3D coordinates, atomic numbers, and stereo-stripped 2D graphs (zero stereo flags, zero CIP calls inside extraction). Feature scaling and RBF bandwidths are fitted strictly on each cohort's unlabeled anchor bath (preserving zero-centered RMS scaling for reflection-odd Clifford channels). Centered Gram norms, pairwise kernel alignment, and effective ranks are logged in `summary.json`.

- **Cohort `RC` (`6` strictly distinct active channels — zero duplicates, zero absent channels):**
  1. `Blind_2D` (stereo-stripped 2D topology; exact `0.0` within-pair diff checked BEFORE any zero-signal shortcut)
  2. `NB_Ring` (Resolvent normal-bundle transport `p=2, τ=0.02` over chordless 5/6-ring tuples)
  3. `Chiral_Acyclic` ($SE(3)$-odd Clifford pseudoscalar summed ONLY over acyclic `not in ring` 4-coordinate atoms)
  4. `Chiral_Ring` ($SE(3)$-odd Clifford pseudoscalar summed ONLY over ring 4-coordinate atoms)
  5. `Global_Spec3D` ($E(3)$-even 3D resistance + Burg heat + Debye + folding)
  6. `Metric_3D2D` ($E(3)$-even 86D 3D/2D distortion ratios)
- **Cohort `AC` (`5` strictly distinct active channels — literal zero ring chiral centers, `Chiral_Ring == 0` & `NB_Ring == 0` removed cleanly):**
  `[Blind_2D, NB_Alkene, Chiral_Acyclic, Global_Spec3D, Metric_3D2D]`.
  (External comparator **`Chiral_All`** — M3D-22 pooled Clifford across all 4-coordinate atoms — is strictly outside the primary bank and equals `Chiral_Acyclic` identically on `AC` calibration, isolating ring-chiral distractor rejection on `RC_test_chiral` for `G5`!)
- **Mandatory Chirality & Diastereomer Parity Controls (Astra Sec. 7):**
  - External ground-truth CIP labels (`R/S`, `E/Z`) computed exclusively with `rdkit.Chem.rdCIPLabeler.AssignStereochemistry` (never legacy CIP).
  - Exact coordinate reflection `JX: (x, y, z) ↦ (-x, y, z)` computed for EVERY accepted `RC` and `AC` molecule without re-embedding; verify `≤ 1e-12` even-channel invariance and `≤ 1e-12` odd-channel antisymmetry.
  - Evaluate separately: real diastereomer pairs (`dR=0, dC=1`), exact mirror pairs (`X` vs `JX`), even-only vs odd-only predictors, and exact reflection-projected readouts `f_C^-(X) = (f_C(X) - f_C(JX))/2`, `f_R^+(X) = (f_R(X) + f_R(JX))/2`. Reflected copies stay inside their original structural component (zero added independent samples).

---

## 4. Data Source, Complete Exclusions & Outcome-Blind Cohort Architecture

- **Mining Partition:** Pinned `hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC` (`d4240af10be3a99139ae33e240afcd1807dcb52d`), strictly `shard_004.parquet .. shard_042.parquet` (`39` shards = `39,000,000` rows; `004..019, 042` untouched by M2D-L16/M3D-22/M3D-23; `020..041` previously scanned only by M2D-L16 for 2D mono-halobenzenes and never used by any prior 3D study `M3D-01..M3D-23`).
- **Complete Exclusion Universe:**
  1. Reconstruct full M3D-22/23 development base connectivity union from `shard_001..003, 043` (verifying exact `4,292,903` SHA `4d2417ee...`) + `dev_shards_excl_v2.json.gz` (`extra_ik14` + `1,480,782` dev multiring Murcko scaffolds).
  2. All **`24,280`** distinct retained prior-study flat SMILES (`16,824` M2D-L16/M3D-01..21 + `4,700` M3D-22 + `2,756` M3D-23; sorted SHA `3025c729e64ca706c5b62e5697f75d8171066f8f7715fe1496c25b365d27da8f`) plus **`2,069`** additional distinct flat SMILES from M3D-23's preserved `r1_rejected_pre_audit/cohort_lock.json` (`26,349` total spent historical/dev flat SMILES!) — recomputing `ik14`, `std_ik14`, nonempty multiring Murcko scaffolds, and enforcing stereo-blind **`ECFP4 < 0.40`** BOTH pre-stopping during shard scanning AND exhaustively in final validation across all splits!
  3. Joint connected components (`ECFP4 >= 0.40`, `ik14`, `std_ik14`, `multiring`) keep all splits mutually disjoint (`max cross-split ECFP4 < 0.40`).
- **Conformer Policy:** Explicit H's, `K = 4` converged `MMFF94` conformers (`ETKDGv3`, deterministic stereo-independent seeds), **ZERO Cremer–Pople rejection**, post-optimization 3D stereochemistry revalidation using `rdCIPLabeler` + independent topological ring parity.
- **Four Mutually Disjoint Multi-Site Cohorts & Explicit Availability Rules:**
  1. **`RC` (`A0_R1_C1` — 1 disubstituted 5/6-ring `cis/trans`, `n_ring_tuples == 1`, `n_alkene_tuples == 0`, AND `1` genuinely acyclic `not IsInRing()` chiral `R/S` center, zero other chiral/double-bond stereo):**
     - `RC_anchor`: `512` singletons
     - `RC_cal_joint`: `160` pairs (`80` Ring-flip `dR=1,dC=0` balanced `40 R + 40 S` spectator; `80` Chiral-flip `dR=0,dC=1` balanced `40 trans + 40 cis` spectator; BOTH labels `(y_ring, y_chiral)` on every molecule!)
     - `RC_test_ring`: `200` singleton-component Ring-flip pairs (`dR=1, dC=0`, balanced spectators where available)
     - `RC_test_chiral`: `250` singleton-component Chiral-flip pairs (`dR=0, dC=1`, fallback floor `200` if scarce)
  2. **`AC` (`A1_R0_C1` — 1 acyclic `CH=CH` alkene `E/Z`, `n_alkene_tuples == 1`, `n_ring_tuples == 0`, literal ZERO ring chiral centers, AND `1` genuinely acyclic `not IsInRing()` chiral `R/S` center):**
     - `AC_anchor`: `512` singletons
     - `AC_cal_joint`: `120` pairs (`60` Alkene-flip balanced `30 R + 30 S`, `60` Chiral-flip balanced `30 E + 30 Z`; fallback window `80..120`)
     - `AC_test_alkene`: `150` pairs (`dA=1, dC=0`, fallback floor `100`)
     - `AC_test_chiral`: `150` pairs (`dA=0, dC=1`, fallback floor `100`)
  3. **`MM_hetero` (`A1_R1_*` — 1 acyclic `CH=CH` alkene + 1 disubstituted 5/6-ring, `n_nb_tuples == 2`, allowing fixed acyclic spectator chiral centers whose local parity stays identically preserved across the pair; strict `C0` subset reported separately!):**
     - Single-site flips (`MM_hetero_ring` `dR=1, dA=0` and `MM_hetero_alk` `dA=1, dR=0`), targeting `150` components per stratum (`preregistered floor = 100` combined or per claimed stratum; `< 100` marks `G3` `UNAVAILABLE / p = 1.0` with full descriptive reporting!).
  4. **`MM_homo` (`A0_R2_*` two disubstituted rings on distinct cores OR `A2_R0_*` two acyclic `CH=CH` alkenes, `n_nb_tuples == 2`, zero shared stereochemical attachment, fixed spectators, automorphism-safe non-exchangeable tuple orbits verified before consulting labels!):**
     - Targets `150` components (`preregistered floor = 100` combined equal-kind aggregate with separate ring-only & alkene-only breakdowns; `< 100` marks `G4` `UNAVAILABLE / p = 1.0` with full descriptive reporting!).

---

## 5. Six Confirmatory Holm-6 Gates (`alpha = 0.05`, IUT, Equal-Component Inference)

All multi-comparator gates use within-gate intersection-union testing (`p_gate = max p_c`), followed by Holm–Bonferroni across all `m = 6` gates (unavailable or uncertified gates get `p = 1.0` while preserving `m = 6`). Continuous loss contrasts use `9,999` deterministic paired component sign flips (and `9,999` intact-component bootstrap CIs); bounded accuracies use exact finite-sample Bernoulli-KL upper p-values across `G` independent components.

1. **`G1` — Joint Multi-Site Scale-Invariant Living CLR (`RC_cal_joint -> RC_test_ring + RC_test_chiral`):**
   - Primary endpoint: equal-weight held-out MSE across the 4 `(flip_type × output_axis)` cells (`RC_test_ring` Ring & Chiral axes; `RC_test_chiral` Ring & Chiral axes).
   - `cav_live` (certified) must strictly beat ALL `9` locked adaptive/static controls on held-out joint MSE:
     `static_unif`, `cav_gamma_only`, `cav_gamma_matched`, `kridge_loocv`, `kta_static`, `cav_shadow`, `cav_shadow_live_rich`, `cav_sham` (mean over 16 component-permuted trajectories), and `cav_additive_rescaled` (matched `-L/(2L_ref)` additive law).
   - Mandatory diagnostics reported on equal footing (NOT conflated with `G1`): `cav_additive_m3d23` (unnormalized historical), `per_axis_kta_loocv`, `best_single_per_axis`, and `static_joint_opt` (L-BFGS-B static optimizer of identical `F(x)`).
2. **`G2` — Bidirectional Living Environmental Switching (`Env-Ring <-> Env-Chiral` on `RC`):**
   - Exact same `RC_cal_joint` molecules, components, kernels, and anchor scales; only the active target column switches.
   - Clone full terminal state `x^A(T)` into all switching arms; refit readout at `t = 0` to NEW environment's true calibration labels (verify exact `0.0` loss gap across all arms at `t = 0`!).
   - Normalized 65-checkpoint trapezoidal time-integrated held-out MSE over `t ∈ [0, 128]` must strictly beat `wrong_env_frozen`, `switch_gamma_only`, `switch_shadow`, and `switch_sham` in **BOTH** directions (`Ring -> Chiral` AND `Chiral -> Ring`). Diagnostics: `cold_B`, `new_env_loocv`, `static_opt_B`, early recovery, terminal loss, and `A -> B -> A` return-switch.
3. **`G3` — Query-Free Simultaneous Multi-Site Recovery (`MM_hetero`, `n_comp >= 100`):**
   - Predict BOTH `(ŷ_R, ŷ_A)` simultaneously on every `MM_hetero` molecule BEFORE revealing which site flipped (using zero-site-ID `NB_Ring` calibrated on `RC_cal_joint` and `NB_Alkene` calibrated on `AC_cal_joint`).
   - Primary pass criteria: simultaneous both-correct accuracy `> 0.85` (Bernoulli-KL), active-site paired accuracy `> 0.90`, active-site individual accuracy beats blind equal-average `NB_Pooled` by `> +0.15` (paired component test), and `Blind_2D` exact `0.0`. Report disagreement-state (`y_R ≠ y_A`) accuracy, strict `C0` subset, and conventional local-plane baseline alongside.
4. **`G4` — Automorphism-Safe Unlabeled Pair-Differential Site Localization (`MM_homo`, `n_comp >= 100`):**
   - Randomize partner order `(M_1, M_2)` independently of labels; verify atom-renumbering, tuple-reversal, and partner-swap invariance; exclude unresolved exchangeable-site orbits (reported separately).
   - Primary endpoint: **unconditional joint accuracy** (exact localization `t̂ = argmax_t |x̄_t(M_1) - x̄_t(M_2)|`, ties = FAIL, **AND** exact signed orientation of BOTH `M_1` and `M_2`!) `> 0.90` via Bernoulli-KL. Report sign-change localization, local-plane differential baseline, and Lean Theorem 10 sufficient-condition coverage.
5. **`G5` — Zero-Recalibration Cross-Motif Chiral-Distractor Isolation (`AC_cal_joint -> RC_test_chiral`):**
   - Calibrated strictly on `AC_cal_joint` (zero ring chiral centers, zero RC scales/labels!).
   - `AC` living multi-output cavity (and matched `Chiral_Acyclic` direct & kernel-only comparators) evaluated zero-recalibration on `RC_test_chiral`: `I > 0.80`, `P > 0.85` (Bernoulli-KL), AND strictly beats `AC`-calibrated pooled `Chiral_All` (`I(ac_live) - I(chiral_all) > 0`, paired component test) — alongside exact-reflection parity & even-only controls.
6. **`G6` — Sealed-Curve Dual-7B Causal Steering from Living-Discovered Multi-Site Readout (`RC_test_ring`):**
   - Reuse M3D-23's sealed molecule-independent `ring3d_prompts.py`, `raw_gpu_qwen.npz`, and `raw_gpu_olmo2.npz` verbatim (`branch_single` on `sh1..6` breadth `>= 4/6`; `dyn_post` on `rg1..8` breadth `>= 5/8`, fallback `<= 5%`), normalizing `cav_live` ring readout strictly via out-of-fold calibration RMS!
   - Pass `I > 0.55`, `P > 0.60`, `R > 0.10`, `F > 0` in BOTH Qwen2.5-7B (`cut21`) and OLMo-2-1124-7B (`cut24`), AND strictly beat `wrong_env_frozen` (with ring readout refitted at `t = 0`!) and `Blind_2D` (`50.0% / 0.0`). Report raw `NB_Ring`, sign-only, and local-plane steering comparators, and explicitly carry forward M3D-23's `ring_v2_stem_2` `complete=false`, heterocycle/*cycloalkane* wording, and sealed-curve reuse caveats.
