# EXP-NEXT-19 (CONV-025, v1.1.0) — Executable Pre-Registration

**Title:** Spontaneous Organogenesis Without Hand-Drawn Walls, Blank-Oscillator Specialization into Tier-2 NPD Meta-Oscillators with Cross-Organ Sympathetic Reawakening, and `LivingMindS4Body` Capacity Scaling (`M = 64 -> 1,024`) & Liquid Crystal Phase Laws  
**Date:** 2026-12-02  
**Version History:** `v1.0.0` (initial draft) -> `v1.1.0` (remediated all `4 P0 / 5 P1 / 3 P2` pre-run adversarial audit findings before confirmatory lock)  
**Package Version:** `zero_nn v0.14.0` (`zero_nn/spontaneous_organogenesis.py`)  
**Upstream Body Substrate (Read-Only):** `Foundation` Stage S4 `LivingMindS4Body` (`d435_body.py`, pinned SHA-256 prefix `26f57a19118b8d6a`, full 2,169-line AST zero-`argmax` verified)  
**Core Scientific Framing:** *No AI, No Neural Networks, All Physics / Math / Geometry.* Every result measures natural spectral, gauge-commutant, and resonant oscillator geometry without neural weights, backpropagation, or ML frameworks.

---

## 1. Scientific Motivation & Gaps Closed

Prior certified experiments (`EXP-NEXT-16` through `EXP-NEXT-18`) established live multi-sector gauge tracking (`SO(32)_world (+) SO(12)_self`), zero-`argmax` oscillator memory inside `Foundation` `LivingMindS2Body`, and pure-physics `50,257`-word speech — but left **three fundamental architectural questions untested**:

1. **Hand-Drawn Organ Walls vs. Spontaneous Organogenesis:** In `EXP-NEXT-16/17/18`, sector boundaries (`[0:32]`, `[32:44]`) were explicitly sliced in advance. Can an undifferentiated resonant cavity exposed to a **dense Haar-scrambled** ($U_{\text{mix}} \in SO(D)$) multi-stream world — with **zero organ labels**, **zero hardcoded organ count $K$**, **zero hardcoded organ dimensions $d_c$**, and **balanced per-organ state covariance** that defeats Static PCA — **spontaneously factorize itself** into exact independent organs via pure Operator-Commutant + Activity-Overlap geometry, isolating severe sensory shocks (`165°` phase inversion) even under open recall (`familiarity_gate=False`)?
2. **Blank Oscillator Self-Specialization & Tier-2 NPD Meta-Oscillators:** Can an undifferentiated pool of $M = 256$ isotropic random oscillators self-organize via strictly continuous-time, **zero-`argmax`** Stuart-Landau resonant plasticity + homeostatic fatigue into organ-specialized territories (beating a matched-recurrence isotropic mixed-stream null), bind raw **unsplit** composite multi-organ events into coherent **Tier-2 NPD Meta-Oscillators** ($R_{\text{meta}}$ evaluated on non-circular `J`-independent episode assemblies under coupled Kuramoto phase dynamics), and achieve **cross-organ sympathetic reawakening** of missing partner organs from a single-organ partial cue — beating even a **non-resonant linear Hebbian associative baseline** (`W_lin = C^T C`)?
3. **Oscillator Network Capacity Scaling (`M = 64 -> 1,024`) & The "Liquid Crystal" Damping Law:** Every prior experiment operated at $M \le 224$ oscillators in $D = 64$. How does the **real, unmodified `Foundation` `LivingMindS4Body`** scale across a `16×` increase in oscillator count (`M = 64 -> 256 -> 512 -> 1,024`) on a correlated episodic stream (`N = 640`, plus matched `75%` utilization load `N = 0.75 * M` proving zero degradation in `1-lit` ODE resolution up to `M = 1,024`)? Does a single-parameter sweep of the homeostatic firing/damping threshold `h_bar` (holding every other physical parameter identical) produce the exact inverted-U **Liquid Crystal phase law** (`Melted Soup < Poised AUTO DampedSafeBgHbar > Frozen Crystal`)? And at matched total `(M = 192, D = 24)`, does a spontaneously factorized multi-organ `LivingMindS4Body` crush a monolithic Flat `LivingMindS4Body` on unseen **Combinatorial Chimera** queries even under open recall (`familiarity_gate=False`)?

---

## 2. Hard Invariants, Boundary Rules & Audit Gates

1. **Zero ML / Zero Neural Networks:** Neither `zero_nn/spontaneous_organogenesis.py` nor `bench_exp_next_19_spontaneous_organogenesis.py` imports `torch`, `mlx`, `transformers`, `sklearn`, `tensorflow`, `jax`, or `keras` (verified via both AST and `sys.modules`).
2. **Strict Separation of Analytical Geometry vs. Zero-`argmax` Physical Dynamics:**
   - **Analytical Operator-Geometry Layer (`discover_spontaneous_organs`):** Exact Procrustes SVD, squared Hilbert-Schmidt affinity $A_{ij} = \|[R_i, R_j]\|_F^2 + \|(R_i - I)(R_j - I)\|_F^2$, normalized graph Laplacian eigengap, deterministic pivoted-QR spectral clustering (Damle–Minden–Ying 2019), and activity-operator $H_c$ log-ratio eigengap. Explicitly documented as analytical matrix geometry (analogous to Procrustes SVD in `EXP-NEXT-16/17/18`), NOT an oscillator firing rule.
   - **Zero-`argmax` Physical Dynamics Layer (AST-audited at runtime):** ALL 2,169 lines of `Foundation` `d435_body.py` PLUS all 5 functions in `PHYSICAL_ZERO_ARGMAX_FUNCTIONS` (`c0_resonant_stuart_landau_ode`, `evolve_blank_oscillator_bank`, `grow_cross_organ_coupling`, `sympathetic_reawakening_cascade`, `kuramoto_meta_oscillator_sync`) MUST have **0** AST occurrences of `argmax`, `argmin`, `argsort`, `argpartition`, `partition`, `sorted`, `sort`, or `max/min(..., key=...)`.
3. **Read-Only `Foundation` Contract:** ZERO writes to `../foundation/` (`git status --porcelain` and `HEAD` checked identical pre- and post-run; `d435_body.py` SHA-256 prefix locked to `26f57a19118b8d6a`).
4. **Zero Diff on Earlier `zero_nn` Modules:** All 18 earlier modules in `zero_nn/` remain untouched (only adding `zero_nn/spontaneous_organogenesis.py`, updating `zero_nn/__init__.py` & `pyproject.toml` to `0.14.0`, and updating the `>= (0, 13, 0)` version floor in `tests/test_reflexive_self_monitoring.py`).
5. **Cryptographic Seed Hygiene:** Every RNG stream draws from a SHA-256 keyed `SeedLedger` with zero additive integer offsets. Machine-checked `0` overlap across `dry_run_v19`, `confirmatory_20fold_v19`, ALL actual `EXP-NEXT-17` seeds, and ALL actual `EXP-NEXT-18` seeds, plus `100%` runtime subset coverage (`used_seeds <= enumerated_seeds`).
6. **Clean Pre-Run Lock & Zero PII:** `--confirmatory` hard-enforces a clean committed git tree (`if git_pre["dirty"]: raise RuntimeError(...)`), deterministic `--workers 6` parity is bit-exact verified against `--workers 1` (`0` diffs at `tol=1e-12`), and PII scrubbing uses runtime-constructed needles with zero literal local paths or usernames in tracked files.

---

## 3. Experimental Design & Fixed Hyperparameters

### Shared Fold Geometry (`n_folds = 20` confirmatory; `n_folds = 2` dry-run)
- **Hidden Multi-Organ World:** $K = 3$ independent non-Abelian gauge organs with **unequal** hidden dimensions `ORGAN_DIMS = (10, 8, 6)` (`World A = SO(10)`, `World B = SO(8)`, `Self = SO(6)`, ambient $D = 24$), scrambled through a fresh fold-specific dense Haar matrix $U_{\text{mix}} \in SO(24)$.
- **Anonymous Token Stream:** `4` non-Abelian generators per organ (`12` active operators, `angle_scale = 0.95`) + `4` pure-identity fillers (`16` tokens total, randomly permuted per fold). Stream length `T_STREAM = 2,400`, `FILLER_PROB = 0.40`, Gaussian observation noise `STREAM_NOISE_STD = 0.03`, `RESET_EVERY = 25`, per-organ norm scaling $\sqrt{d_c / D}$ so ambient state covariance is variance-balanced across organs (anti-PCA control).

### Family 1 — Spontaneous Organogenesis Without Hand-Drawn Walls (`H1a, H1b, H1c`)
- **Arms:**
  1. `spontaneous`: `discover_spontaneous_organs` on Procrustes operators (ZERO labels, ZERO $K$, ZERO $d_c$, ZERO $U_{\text{mix}}$).
  2. `static_pca`: Contiguous PC blocks of `states_obs` (given oracle `(10, 8, 6)` dims).
  3. `naive_axis`: Coordinate slices `[0:10]`, `[10:18]`, `[18:24]` (given oracle `(10, 8, 6)` dims).
  4. `random_orth`: Random Haar orthogonal split (given oracle `(10, 8, 6)` dims).
  5. `flat`: Undifferentiated $D = 24$ cavity (`M = 192`, `H1c` shock recall).
  6. `oracle`: Ground-truth $U_{\text{mix}}$ organ bases (upper-bound reference).
- **`H1c` Held-Out 1-Step Associative Transition Recall Under Severe `165°` Organ-A Shock (Steps `12..35`):**
  - Generate `N_TRAJ_MEM = 36` sequential simultaneous 3-organ state transitions `(x_t, y_t)` and store all 36 pairs in real `LivingMindS4Body` banks of matched total capacity `M_TOTAL_H1C = 192` (`192 // k_hat` oscillators per discovered organ for partitioned arms; `192` for `flat`), using default `S4BodyConfig` (`gap_steps=24`, `DampedSafeBgHbar=True`).
  - Query steps `12..35` (`24` shocked queries, independent 1-step associative recall — no autoregressive feedback) where **Organ A ONLY** suffers a **`165°` phase-inversion sensory shock** while Organs B and Self receive mild `10°` sensory jitter.
  - **Primary Confirmatory Mode:** **Open recall (`familiarity_gate=False`)**, giving `flat` ZERO familiarity-threshold handicap (matching `H3c`'s exact fairness standard).
  - **Secondary Diagnostic:** **Live gated recall (`familiarity_gate=True`)**, logging `n_1lit_shocked_organ_a` (expected `0`, healthy shock quarantine) separately from `n_1lit_unshocked_bs` (expected `~100%`).
  - Metric: mean unshocked Organ B + Self recall cosine over shocked steps `12..35`.

### Family 2 — Blank Oscillator Specialization, Tier-2 NPD Meta-Oscillators & Sympathetic Reawakening (`H2a, H2b, H2c`)
- **Initial Substrate:** $M = 256$ blank isotropic unit vectors on $S^{23}$ (`ZERO` labels, `ZERO` $U_{\text{mix}}$, `ZERO` `argmax`).
- **Phase A (Development):** `N_DEV_EVENTS = 2,000` unlabeled single-organ sensory events (`55%` recurring across `3 × 12 = 36` per-organ prototypes with `0.03` jitter + `45%` fresh manifold points) evolved via `evolve_blank_oscillator_bank` (`eta_hebb=0.45`, `fatigue_decay=0.9985`, `fatigue_gain=0.35`, `fatigue_strength=1.2`, `n_steps=30`, `dt=0.06`, `g_drive=14.0`, `gamma_inh=1.8`, `mu_base=0.35`).
  - **Matched-Recurrence Isotropic Mixed-Stream Null (`mixed_stream_null`):** Exact same `evolve_blank_oscillator_bank` dynamics run from the exact same `k_init` on `2,000` isotropic mixed $S^{23}$ events with **identical `55%` recurrence across `36` isotropic mixed prototypes** (`0.03` jitter) + `45%` fresh isotropic $S^{23}$ points — isolating organ-subspace factorization from prototype recurrence.
- **Phase B (Composite Episodic Binding):** Present `12` **raw unsplit composite scrambled vectors** `comp_eps[e] = normalize(x_A[e] + x_B[e] + x_S[e])` (`6` repeats, `0.03` jitter) to `grow_cross_organ_coupling` (`gamma_inh=0.15`, `g_drive=16.0`, `mu_base=0.10`, `n_steps=45`, `dt=0.06`) -> symmetric Frobenius-normalized coupling matrix $J_{ij}$ (`diag = 0`).
- **Phase C (Non-Circular Tier-2 Kuramoto Meta-Coherence & Cross-Organ Sympathetic Reawakening):**
  - **Non-Circular Tier-2 Assembly Weights (`H2b`):** Compute `w_meta[e]` **strictly independently of `j_coup`** directly from the Tier-1 resonant response to the raw unsplit composite episode:
    `w_meta[e] = c0_resonant_stuart_landau_ode(k_spec @ comp_eps[e], None, n_steps=45, dt=0.06, g_drive=16.0, gamma_inh=0.15, mu_base=0.10)`.
    Evaluate that EXACT identical `w_meta[e]` across `coupled` ($J$), `permuted_j` ($P J P^\top$, exact spectrum & degree-distribution preserving null), and `uncoupled` ($J = 0$) via `kuramoto_meta_oscillator_sync` (`n_steps=60`, `dt=0.05`, `k_sync=18.0`, `omega_std=0.05`).
  - **Cross-Organ Sympathetic Reawakening (`H2c`):** Present ONLY a noisy (`0.04` jitter strictly confined inside Organ A: `true_bases[0] @ z_a`, so Organ B & Self components are **identically zero** to machine precision `1e-16`) Organ-A cue into `sympathetic_reawakening_cascade` (`n_steps_cue=40`, `n_steps_symp=40`, `dt=0.06`, `g_cue=14.0`, `gamma_cue=2.5`, `g_symp=12.0`, `gamma_symp=0.20`, `symp_gain=2.2`, `mu_base=0.15`).
  - Compare `coupled` ($J$) against THREE baselines on missing Organ-B + Self recall cosine:
    1. `uncoupled` (`y_direct = p_cue @ k_spec`, $J = 0$),
    2. `permuted_j` ($P J P^\top$),
    3. `linear_hebbian` (non-resonant linear associative memory `W_lin = comp_eps.T @ comp_eps`, `y_lin = W_lin @ cue_a`, testing resonant attractor advantage over linear cross-talk when `N_EPISODES = 12 > d_A = 10`!).

### Family 3 — Real `LivingMindS4Body` Capacity Scaling (`M = 64 -> 1,024`), Liquid Crystal Law & Combinatorial Chimera Recall (`H3a, H3b, H3c`)
- **`H3a` Correlated Episodic Capacity & Zero-`argmax` Resolution Scaling (`M in {64, 256, 512, 1024}`):**
  - *Physical Mechanism Note:* `LivingMindS4Body.present_and_learn` recruits spare registers FIFO for `t < M` and routes post-saturation writes (`t >= M`) through an open competition that concentrates onto a subset of hub slots, preserving early primacy slots while dropping post-saturation events. Scaling `M` from `64` to `1,024` therefore measures **correlated episodic memory capacity** across a fixed `N = 640` stream (`D = 128`, `SCALE_CONE_CORR = 0.60`), complemented by a **Matched `75%` Utilization Load Diagnostic (`N = 0.75 * M`: `48, 192, 384, 768`)** proving zero degradation in `1-lit` zero-`argmax` ODE selectivity across a `16×` oscillator scale-up.
  - Probe 4 **non-straddling** windows cleanly inside each scale bracket (`20` queries each = `80` queries per scale, **identical paired `14°` noisy query vectors across all 4 scales**, `familiarity_gate=True`):
    `w1_t000_019` (`[0, 20)`), `w2_t160_179` (`[160, 180)`), `w3_t380_399` (`[380, 400)`), `w4_t600_619` (`[600, 620)`).
- **`H3b` 1-Parameter Liquid Crystal Phase Law (`M = 256, D = 128, N = 160`):**
  - Correlated stream (`LC_CONE_CORR = 0.72`), probed on `40` evenly spaced items using **identical paired `16°` noisy query vectors across all 7 regimes** (`familiarity_gate=True`).
  - Sweep ONLY `h_bar` while holding EVERY other `S4BodyConfig` field identical:
    - Confirmatory 3-point inverted-U test: **Melted Soup** (`static_h_bar=0.55`, `h_bar_damped_safe=False`) vs. **Poised Liquid Crystal** (`AUTO DampedSafeBgHbar`, default config) vs. **Frozen Crystal** (`static_h_bar=0.98`, `h_bar_damped_safe=False`).
    - Diagnostic 7-point full curve logged: `0.45, 0.55, 0.65, AUTO, 0.85, 0.96, 0.98`.
- **`H3c` Combinatorial Chimera Recall at Matched Total `(M = 192, D = 24)`:**
  - Store `N_CHIMERA = 48` scrambled composite memories `(K_A[i], K_B[i], K_S[i]) -> (V_A[i], V_B[i], V_S[i])` in `spontaneous` (`192 // k_hat` per discovered organ), `flat` (`1 × 192`), `static_pca` (`3 × 64`), `naive_axis` (`3 × 64`), and `oracle` (`3 × 64`).
  - Query `48` unseen **Combinatorial Chimera** vectors `(K_A[i], K_B[(i+17)%48], K_S[(i+31)%48])` with `10°` per-organ jitter, evaluating mean 3-organ recall cosine against `(V_A[i], V_B[(i+17)%48], V_S[(i+31)%48])`.
  - **Primary Confirmatory Mode:** Open recall (`familiarity_gate=False`, giving `flat` ZERO threshold handicap!). Live gated recall (`familiarity_gate=True`) is also logged as a secondary diagnostic.

---

## 4. Pre-Registered Confirmatory Hypotheses (3 Families × 3 Holm-3 IUT = 9 Hypotheses)

Each family controls family-wise error rate via **Holm–Bonferroni across its 3 hypotheses (`alpha = 0.05`)**. Every hypothesis uses exact $2^m$ paired two-sided Wilcoxon signed-rank tests across all `n_folds = 20` blind folds combined by **Intersection-Union Testing (`IUT`)**, requiring **ALL** conjunction subtests to be simultaneously:
1. in the pre-registered favorable direction (`mean_diff > 0` and `W+ > E[W+]`),
2. statistically significant after family-wise Holm-3 correction (`p_holm < 0.05`), AND
3. at or above its pre-registered practical effect-size floor (`mean_diff >= floor - 1e-12`, ULP-safe).

| ID | Family | Hypothesis & Conjunction Subtests | Pre-Registered Practical Margin Floor |
|---|---|---|---|
| **H1a** | F1 | **Spontaneous Subspace Recovery:** `spontaneous` `mean_grassmann` > `static_pca`, `naive_axis`, AND `random_orth` | `mean_diff >= +0.40` on all 3 subtests |
| **H1b** | F1 | **Cross-Organ Leakage Suppression & Operator Purity:** `spontaneous` `(-mean_cross_leakage)` > `static_pca`, `naive_axis`, AND `random_orth`; AND `active_operator_ari` > `0.90` | `leakage_reduction >= +0.20` on all 3 AND `mean(ARI) >= 0.95` (`mean_diff >= +0.05`) |
| **H1c** | F1 | **Open-Recall Severe-Shock Isolation (`165°` Organ-A Shock, `familiarity_gate=False`):** `spontaneous` unshocked B+S 1-step recall cosine > `flat`, `static_pca`, `naive_axis`, AND `random_orth` | `mean_diff >= +0.25` on all 4 subtests |
| **H2a** | F2 | **Blank Oscillator Self-Specialization:** full-bank `mean_entropy_spec` (`1 - H/log 3`) post-plasticity > `birth` AND > `mixed_stream_null` (matched `55%` recurrence) | `mean_diff >= +0.25` on both subtests |
| **H2b** | F2 | **Emergent Tier-2 NPD Meta-Oscillator Coherence (Non-Circular `w_meta`):** Kuramoto `R_meta` (`coupled`) > `permuted_j` AND > `uncoupled` | `mean_diff >= +0.20` vs `permuted_j` AND `>= +0.35` vs `uncoupled` |
| **H2c** | F2 | **Cross-Organ Sympathetic Reawakening (Organ-A-Only Cue):** missing Organ-B + Self recall (`coupled`) > `uncoupled`, > `permuted_j`, AND > `linear_hebbian` (`W_lin = C^T C`) | `mean_diff >= +0.50` vs `uncoupled` & `permuted_j`; `>= +0.12` vs `linear_hebbian` |
| **H3a** | F3 | **Correlated Episodic Capacity Scaling (`M = 64 -> 1,024`, Non-Straddling Windows):** strict monotonic ladder `M=1024 > M=512`, `M=512 > M=256`, `M=256 > M=64`, AND `M=1024 > M=64` | `mean_diff(1024 - 64) >= +0.50` AND `>= +0.05` on each adjacent step |
| **H3b** | F3 | **1-Parameter Liquid Crystal Inverted-U Law:** `AUTO DampedSafeBgHbar` recall cosine > `Melted Soup (h_bar=0.55)` AND > `Frozen Crystal (h_bar=0.98)` | `mean_diff >= +0.40` on both sides of inverted-U |
| **H3c** | F3 | **Combinatorial Chimera Recall (Open Recall, Matched `M=192, D=24`):** `spontaneous` 3-organ chimera cosine (`familiarity_gate=False`) > `flat`, `static_pca`, AND `naive_axis` | `mean_diff >= +0.35` on all 3 subtests |

---

## 5. Planned Diagnostics & Candid Reporting Rules

In addition to the 9 confirmatory hypotheses, the frozen JSON and programmatically generated findings report will record without cherry-picking:
- Exact `K_hat == 3` rate and exact `sorted(discovered_dims) == [6, 8, 10]` rate across all 20 folds;
- Oracle parity gaps (`cos_oracle - cos_spontaneous`) in `H1c` (both open & gated) and `H3c` (both open & gated);
- `H1c` live-gated (`familiarity_gate=True`) Organ-A shock quarantine (`0-lit` rate on shocked Organ A) reported separately from unshocked Organ B + Self `1-lit` selectivity;
- Full-bank AND specialized-only (`purity > 0.85`) blank-oscillator territory counts vs. hidden unequal dimensions `(10, 8, 6)`;
- All 4 non-straddling stream windows, `1-lit` rates, and wall times at `M in {64, 256, 512, 1024}` PLUS **Matched `75%` Utilization Load Scaling (`N = 0.75 * M`: `48, 192, 384, 768`)** proving zero crowding collapse in zero-`argmax` `1-lit` ODE resolution at `M = 1,024`;
- Full 7-point Liquid Crystal `h_bar` curve (`0.45, 0.55, 0.65, AUTO, 0.85, 0.96, 0.98`);
- Any fold failures, unexpected nulls, or edge anomalies reported verbatim with root-cause forensics.
