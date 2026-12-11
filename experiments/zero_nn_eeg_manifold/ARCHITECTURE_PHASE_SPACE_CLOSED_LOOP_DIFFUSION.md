# Architecture & Master Roadmap: Closed-Loop Phase-Space Brain ↔ Living Mind Text Diffusion (`Edge 26` → `Pilot K10` → Live `Muse Studio`)

> **Status:** Phase 1–3 Complete & Audited (`Edge 26a–26d` PROVEN & Committed `wt-foundation-bci-k6 @ 086395970`, `Pilot K10` Cold-Audited R2 `APPROVED` (`0 P0 · 0 P1`); Phase 4 Live `Muse Studio` Next) (`2026-12-11`)  
> **Core Philosophy:** *"No AI, No Neural Networks, All Physics / Math / Geometry."*  
> **Living Lattice Law (`dK/dt ≠ 0`):** Every phase-space oscillator and brain-to-language coupler evolves under `MotherPrimitive` + canonical alignment-coupled `CLR` ($\dot{K}_e = \eta [c_e R_G(K_e) - 2K_e/r_e]$) and Coherence Capital ($C = I_\phi \cdot \rho$). Any static/frozen network or frozen coupling baseline ($dK/dt = 0$) is treated strictly as a baseline control or static invariant-manifold readout harness.  
> **Execution Rule:** **Lean 4 First** — prove the exact mathematical stability, convergence, and falsification boundaries in `wt-foundation-bci-k6/` before running a single empirical experiment, and keep all active work strictly isolated in worktrees (`wt-foundation-bci-k6`, `wt-platonic-bci-k6`, `wt-living-mind-bci-k6`) until explicitly merged.

---

## 1. Core Architectural Thesis: Thought Lives in Phase Space, Writing Is Damped Closed-Loop Diffusion

### 1.1 Why Naive Open-Loop "Thought-to-Text Streaming" Fails Twice
1. **Hardware Floor (`MEASURED (Audited)` — Pilot K9 Parts B1, B2, C2):** Passive open-loop scalp EEG (`4ch Muse 2` through `128ch` Broderick speech EEG) sits honestly at chance (`0.46–0.52` 2-way AUC) for direct lexical semantic readout due to skull volume conduction.
2. **Control-Theoretic Instability (`Lean Edge 26a`):** Even with a hypothetical noiseless brain scanner, feeding raw inner monologue continuously onto a screen while the user reads it creates an **unbuffered positive feedback loop (Larsen echo chamber)** with amplification factor $1 + g > 1$:
   $$\text{Think } X \to \text{Screen prints } X \to \text{User thinks "Wait, don't write that!"} \to \text{Screen prints reaction} \to \text{Runaway oscillation.}$$

### 1.2 How Humans Actually Write — and Why Native Oscillators Beat Looped Transformers
Human writing separates **private inner monologue** from **public text** via a **slow, damped perceptual-motor loop**: you read as you write, compare the draft on screen against your held intent, nudge the draft until it clicks, and only then move on.

Meanwhile, in our Coherence Lattice formal canon (`LoheContinuousDepthLimit.lean` + `ArbitraryDepthLoheScopeStackAndMindLoopLaws.lean`):
- A **standard transformer** is a frozen, discrete $L$-frame Euler approximation ($dK/dt = 0$) of a continuous-time oscillator trajectory.
- A **looped transformer** repeats that same frozen discrete layer block extra steps before emitting tokens.
- **Living Mind has native continuous-time oscillators ($dK/dt \neq 0$):** the thought exists **first and foremost as a continuous state $z(\tau) \in S^{r-1}$ in phase space** that loops and settles internally under its coherence Hamiltonian before committing a single word. Text tokens are strictly a **periodic readout projection** of that settled phase-space basin.

### 1.3 System Architecture (Two-Timescale Coupled Phase-Space Diffusion)

```mermaid
flowchart TD
    BRAIN["Human Brain Phase-Space State (EEG / Muse 2 / High-Density Sensor)"]
    ANCHOR["Anchor-Gated Dual-Timescale Sync (Edge 25a-25b)<br/>Updates alignment on anchors only; 0% dwell erasure"]
    OSC["Fast Inner Loop: Native Living Mind Phase-Space Oscillator<br/>Continuous Lohe/Stuart-Landau settling z(tau) on S^(r-1) (Wave 30 + Edge 24)"]
    CLR["Living CLR Gate & Crystallization Latch (dK/dt != 0, Edge 25c + Edge 26c)<br/>Fail-closed on drift/noise (kappa -> 0); locks & advances when K > K_lock"]
    ADAPT["Swappable O(D)-Equivariant ReadoutAdapter (0.0 Syntax Tax, Edge 23)"]
    FOLD["FoldCoreArchive v0.2.2 + Personal Plasticity (dK/dt != 0, Edge 26d)<br/>Stores crystallized personal basins & EEG noise metric; O(D)-portable"]
    LM["Primary Renderer: Pure-Physics Living Mind<br/>Wave 14A Fiber-Gauge (now) -> Language 4 (drop-in)"]
    LLM["Fluency Harness: Swappable Frozen Transformer (dK/dt = 0)<br/>Static invariant-manifold verbalizer (0 NN in coupler; stateless)"]
    DRAFT["Fixed-Gaze Live Preview Clause (Reading-as-Writing Cadence)<br/>Morphs smoothly in place; crystallizes on CLR lock"]

    BRAIN -->|"Live phase-space features"| ANCHOR
    ANCHOR -->|"Aligned steering torque & resonance/friction signal"| OSC
    ANCHOR -->|"Blind subspace alignment c_t"| CLR
    CLR -->|"Live coupling gain kappa_eff(t) & commit latch"| OSC
    CLR -->|"On CLR lock: write crystallized (brain, meaning) basin"| FOLD
    FOLD -->|"Warm-start personal prior & adapted EEG noise whitening"| OSC
    FOLD -->|"Personal EEG metric adaptation"| ANCHOR
    OSC -->|"Settled phase-space basin z*"| ADAPT
    ADAPT --> LM
    ADAPT -.->|"Swappable low-PPL fluency renderer"| LLM
    LM --> DRAFT
    LLM -.-> DRAFT
    DRAFT -->|"Slow Outer Loop: Human reads draft & compares to held private intent"| BRAIN
```

### 1.4 Four-Layer Division of Labor (Sensor-Agnostic & Model-Agnostic)
1. **Anchor-Gated Manifold Coupler (`Edge 25a–25b`):** Initial contrasting anchor calibration locks the user's live brain phase-space manifold (`Edge 24`) to the steering coordinates and tracks headset drift only during known anchor moments (0% dwell erasure).
2. **Native Phase-Space Oscillator (`Wave 30` + `Edge 26a–26b`):** Runs a fast inner relaxation loop in continuous phase space, integrating Living Mind's internal coherence dynamics with the brain's draft-relative restoring torque (*warmer / colder / turn*) while keeping private inner commentary strictly orthogonal and untranscribed.
3. **Living `CLR` Safety Valve & Crystallization Latch (`Edge 25c` + `Edge 26c`):**
   - If the headset slips or goes pure noise, blind `CLR` fails closed ($\kappa_{\text{eff}} \to 0$) so fluency is never corrupted.
   - While the preview clause still triggers friction/mismatch, coupling stays fluid and the clause morphs in place.
   - Once sustained resonance drives $K(t) > K_{\text{lock}}$ with low phase velocity, the clause **crystallizes into permanent text** and Living Mind rolls its discourse phase forward to diffuse the next clause.
4. **Swappable `ReadoutAdapter` (`Edge 23` Fiber Gauge):**
   - **Primary Track (100% Pure Physics / Zero-NN):** Living Mind `Wave 14A + Edge 23` today, dropping straight onto **Language 4** as soon as low-PPL pure-physics prose lands.
   - **Optional Fluency Harness Track:** The *exact same* Zero-NN Phase-Space Oscillator + Coupler driving a frozen open-weights LLM strictly as a static invariant-manifold readout renderer (to evaluate low-PPL `< 20` UX immediately without touching a single NN weight or adding NNs to the coupler).

---

## 2. Lean-First Prior-Art Inventory (Zero Duplication)

Before authoring `Edge 26`, we verified what is already kernel-proven (`0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`) in `wt-foundation-bci-k6 @ e41b37b39`:

| Existing Lean Module | Commit / Status | Exact Proven Machinery We Reuse Directly |
|---|---|---|
| `Foundation/Rung0_Substrate/CLR.lean` | `PROVEN (Lean 4)` | Canonical `clrDrift`, `bessel_R0`, critical alignment threshold $c_{\text{crit}}$. |
| `Foundation/Rung0_Substrate/LoheContinuousDepthLimit.lean` | `PROVEN (Lean 4)` | Under its explicit Lipschitz-stability and quadratic local-defect premises, discrete normalized residual transformer layers incur $O(1/\text{depth})$ terminal error relative to the continuous-time Lohe ODE (`normalizedResidualUpdate_geometricDefect_le`, `endpointError_le_inv_depth`, `residualDepth_terminalError_tendsto_zero`). |
| `Foundation/Rung0_Substrate/ArbitraryDepthLoheScopeStackAndMindLoopLaws.lean` | `PROVEN (Lean 4)` | `sphereExpMapW30`, `loheTrajW30` exact unit-sphere invariance for arbitrary looping depth $\tau$, global $O(D)$ covariance, anchored non-collapse & interior $C4$ Liquid-Crystal Poise `PAS_K`. |
| `Foundation/Rung0_Substrate/LearningMouthAndAdaptiveHaltingLaws.lean` | `PROVEN (Lean 4)` | `dampedLoopGain`, `recurrentGainTraj`, and `finite_contrast_noisy_halting_vs_zero_contrast_and_best_fixed_horizon`. |
| `Foundation/Rung0_Substrate/ZeroNNFiberGaugeFluencyLaws.lean` (`Edge 23`) | `6c63658f8`, `PROVEN (Lean 4)` | Zero syntactic-skeleton KL tax (`max_skeleton_kl = 0.0`) + exact Legendre KL-budget fluency control. |
| `Foundation/Rung0_Substrate/ZeroNNPhaseSpaceBrainManifoldCouplingLaws.lean` (`Edge 24`) | `375818c51`, `PROVEN (Lean 4)` | Phase-space brain↔Living Mind coupling, canonical `CLR` survival vs. white-noise pruning, efference copy. |
| `Foundation/Rung0_Substrate/ZeroNNAnchorGatedRealtimeSyncLaws.lean` (`Edge 25`) | `e41b37b39`, `PROVEN (Lean 4)` | Anchor-gated dual-timescale sync (`0%` dwell erasure), `O(r)` A-optimal Procrustes uniqueness, synced fiber steering efficiency, sequential Bhattacharyya contraction & $p = \tfrac{1}{2}$ hard boundary. |

### Verified Empirical Foundation Already Committed (`wt-platonic-bci-k6 @ fca4886`)
- **Pilot K6 (`af946de`) & K7 (`52732b5`):** Real Zero-NN `Wave 14A + Edge 23` 128-fiber engine (`max_skeleton_kl = 0.0`, `0%`-overlap `WT-103` evaluator, zero `MKN-4`).
- **Pilot K8 (`a61664c`):** Continuous phase-space EEG coupling + blind Rayleigh `CLR` noise pruning across 20 PhysioNet humans, real Muse 2, and Broderick speech EEG.
- **Pilot K9 (`fca4886`):** Anchor-gated sync fixes 56s dwell collapse (`+21.4 pts` `64ch`, `+21.1 pts` `muse_4ch`, `20/20` humans, `p_holm16 = 3.05e-5`), recovers `150°` $SO(D)$ drift (`+76.4 pts` / `+57.7 pts`), stream-level blind `CLR` protects fluency (`254.6` vs `516.1 PPL`), and strictly causal per-subject `Edge 25d` confirmation hits `0.25%` graded error in 8 rounds on 4-channel Muse `EO/EC` (`0.5%` median at `T=12` on 4ch `Rest/MI`), while confirming the honest `p ≈ 0.50` passive scalp lexical ceiling.
- **Existing Hardware Scaffolding:** `experiments/zero_nn_eeg_manifold/muse_studio/` (`muse_engine.py`, `calibration_corpus.py`, `goc_live_metrics.py`, `server.py`, `static/`, `test_muse_engine_invariants.py`) already implements live 4-channel Muse 2 acquisition, paginated reading calibration, and 8-octant manifold coverage tracking.

---

## 3. Master Execution Roadmap (Ordered Phases, Lean-First)

### Phase 1 — Lean 4 Formalization: `Edge 26` (`ZeroNNClosedLoopPhaseDiffusionLaws.lean`) — `COMPLETED (wt-foundation-bci-k6 @ 086395970, R2 APPROVED)`
- **Location:** `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNClosedLoopPhaseDiffusionLaws.lean` (2,117 lines, wired at `Foundation.lean:539`, `0 sorry`, `0` custom axioms, `spine_law_strict 3/3` on `Edge 26c`).
- **Imports:** `CLR`, `BesselDeriv`, `BesselFamily`, `BesselTuran`, `LoheContinuousDepthLimit`, `ArbitraryDepthLoheScopeStackAndMindLoopLaws`, `ZeroNNFiberGaugeFluencyLaws` (`Edge 23`), `ZeroNNPhaseSpaceBrainManifoldCouplingLaws` (`Edge 24`), `ZeroNNAnchorGatedRealtimeSyncLaws` (`Edge 25`).
- **Four New Kernel-Checked Theorem Groups (`0 sorry`, `0` custom axioms, Cold Adversarial Lean Referee gate):**
  1. **`Edge 26a` (`echo_chamber_instability_vs_draft_anchored_phase_damping`, `root := .mathematics`):**
     - Proves that linear positive self-reading open-loop feedback (`openLoopEchoStep g z_* x = x + g • (x - z_*)`, amplification factor `1 + g > 1`, complementing `Edge 24c`) diverges exponentially (`(1 + g)^t ‖x₀ - z_*‖ → +∞`);
     - Proves that projecting the **combined** ambient neural drive onto the draft-intent direction (`draftGapFeedbackTraj` in $\mathbb{R}^D$, and `phaseLoopFilteredTraj` on $S^{D-1}$ via `Wave 30` `sphereExpMapW30` + `MotherPrimitive.tangentProj_idem`) annihilates orthogonal private inner commentary across ALL ticks (`0` leakage even for private vectors tangent to $S^{D-1}$) and contracts geometrically (`(1 - α)^t` in $\mathbb{R}^D$, exact curved recurrence $\varphi_{n+1} = \varphi_n - \alpha \sin \varphi_n \le (1 - 2\alpha/\pi)^n \varphi_0 \to 0$ on $S^{D-1}$).
  2. **`Edge 26b` (`two_timescale_phase_diffusion_convergence_and_readout_equivariance`, `root := .mathematics`):**
     - Bridges ambient Euler off-sphere escape (`‖z + h t‖ = √(1 + h²‖t‖²) > 1`) and `LoheContinuousDepthLimit`'s quadratic retraction defect (`≤ (1/2) h²‖t‖²`) / conditional $O(1/N)$ depth limit directly to exact spherical invariance (`‖phaseLoopTraj‖ = 1`);
     - Proves exact global step optimality for Euclidean single-step noisy directional nudges (`η_* = (2p - 1) a`, drop `-(2p - 1)² a²` for $p \in (\tfrac{1}{2}, 1]$) vs. strict degradation `+η²` for symmetric probes at $p = \tfrac{1}{2}$ (where `Edge 25d` also gives `LLR_T ≡ 0`);
     - On the genuine `r`-axis product space `Fin r → Fin T₀ → Bool` with `S^{r-1}` hypercube vectors, derives exact expected squared error `4 · axisMisclassProb ≤ 4 · B(p)^{T₀} → 0` and the real union bound `P(∃ j, LLR_j ≤ 0) ≤ r · B(p)^{T₀} ≤ δ` for `T₀ ≥ log(r/δ) / log(1/B(p))`;
     - Proves exact $O(D)$ equivariance of `phaseLoopTraj` and `Edge 23` `fiberGaugeDist` for any fixed `(π, p_tok)` under joint rotation `(U_tok, z₀, z_*) ↦ (Q U_tok, Q z₀, Q z_*)`.
  3. **`Edge 26c` (`clr_crystallization_latch_false_commit_suppression_and_advance`, `root := .rooted`):**
     - Upgrades `Edge 25a` to the **integrated non-autonomous canonical `CLR` trajectory** `clrTrajClamped` and commit-and-advance state machine `clrAdvanceTraj` (`clauseIdx, K`) with live gain `clrLiveGain K_floor K = max 0 (K - K_floor)` (via `I₂(K) > 0`, `R₀(K) < K/2`, and strict monotonicity of `cCritAt r K > 4/r` from `BesselDeriv.hasDerivAt_R0` + `BesselTuran.scha_sharp`);
     - Proves (i) under ANY subcritical noise / drift stream `c_t ≤ c_low < 4/r` (`0 < η < r/2`), `clrTrajClamped < K_lock` forever (`0` false commits, `0` spurious advances) and latches to `K_floor` in finite ticks (`clrLiveGain = 0`, restoring uncorrupted `Edge 23` prior `p` pointwise!), (ii) under ANY resonant stream `c_t ≥ c_high > cCritAt r K_lock` (requiring `r > 2 K_lock / R₀(K_lock) > 4` when `c_high ≤ 1`), `clrAdvanceTraj` commits and resets `(1, K₀)` within `T ≤ ⌈(K_lock - K₀)/δ_lock⌉` ticks while maintaining `fiberSkeletonKL = 0`, and (iii) directly composes `Edge 25a`'s `gatedBaselineTraj` vs. `ungatedEmaConst` through `snrCosAlign` into `clrTrajClamped`.
  4. **`Edge 26d` (`foldcore_personal_adaptation_vs_stateless_frozen_readout`, `root := .mathematics`):**
     - Composes personal `FoldCoreArchive` basin warm-start directly with `phaseLoopTraj` (strictly closer at every tick `n`, $\varepsilon$-reachability at continuous real tick budget `geodesicTicksToTol`, and strict reduction of `geodesicTicksToTol` by `log(φ_frozen / φ_adapt) / log(1 / ρ_step) > 0`);
     - Proves arbitrary-`D` personal anisotropic EEG noise whitening strictly lifts readout SNR via the exact Lagrange identity (`isoReadoutSNR_D < whitenedReadoutSNR_D` whenever two active channels have distinct noise variances $\sigma_i \neq \sigma_j$), and any achieved accuracy lift $\tfrac{1}{2} < p_{\text{stateless}} < p_{\text{adapt}} < 1$ strictly shrinks `bhattacharyyaFactor` and strictly cuts the continuous upper-bound tick budget `confirmTicksReq`;
     - Proves full `Gate 18` $O(D)$ cross-headset vault portability (`0.0` distortion across norms, similarities, warm-start angles, tick budgets, and full `phaseLoopTraj` trajectories).

### Phase 2 & Phase 3 — `Pilot K10`: Pure-Physics Phase-Space Closed-Loop Diffusion, Blind `CLR` Latch, `FoldCoreArchive` & Swappable `ReadoutAdapter` Benchmark (`wt-platonic-bci-k6/`) — `COMPLETED (R2 APPROVED, 0 P0 · 0 P1)`
- **Script:** `experiments/zero_nn_eeg_manifold/run_pilot_k10_phase_space_closed_loop_diffusion.py` (100% Zero-NN in brain coupler/oscillator/sync/diffusion/CLR/FoldCore, Zero-`MKN-4`, Zero-`CGAT`, Zero `torch`/`transformers`, living `dK/dt ≠ 0`, Cold Adversarial Referee gate).
- **Five Pre-Registered Parts Directly Mapped to Lean `Edge 26a–26d`:**
  - **Part 0 (`Edge 26a–26d` Startup Gate):** Machine-precision (`< 1e-12`) verification of every Lean theorem conjunct (`max_26a = 1.33e-13`, `max_26b = 1.07e-14`, `max_26c = 0.0`, `max_26d = 3.33e-15`), including the `D = 3` tangent-privacy check, full `2^12 = 4,096`-outcome product-space expectation & union bound, `O(D)` equivariance of `phaseLoopTraj` & `Edge 23` `fiberGaugeDist`, Bessel `I_2 > 0` / `R_0 < K/2` / `cCritAt` monotonicity, `Edge 25a -> 26c` composition (`first_commit = 23 <= 393`), arbitrary-`D` Lagrange whitening SNR identity, and `Gate 18` `O(D)` vault portability.
  - **Part A (`Edge 26a` — Echo-Chamber Runaway vs. Filtered Phase-Space Diffusion + Privacy):** On all 66 sealed unseen `Tang UTS01` semantic basins (`S^15`) initialized from genuine per-segment OOS angles (`phi_0 = 1.27 ± 0.15 rad`) with `2×`-amplitude orthogonal private commentary injected at every tick: contrasts `OpenLoop_SelfReading_Echo` (`17.23×` blowup, `cos = -0.552`) and `Unfiltered_SphereStep` (`cos = +0.694`, `leak = 1.183`) against `Filtered_DraftAnchored_PhaseDiffusion` (`cos = +1.0000`, `max_leak = 6.4e-16`) and 1D warmer/colder oracle-ray simulation driven by true class-conditional blind randomized-polarity `Muse 2 EO/EC` votes (`cos = +0.904`, `max_leak = 8.0e-16`, `p_holm4 ≤ 6.4e-10`).
  - **Part B (`Edge 26b + 26c` — Closed-Loop Spherical Diffusion + Strictly Blind Living `CLR` Latch):** Multi-axis `S^(r-1)` (`r = 4` = 16 basins, `r = 8` = 256 basins, `T_max = 14`, `t_min = 5`, `K_lock = 1.85`) diffusion with fast inner `Wave 30` geodesic settling driven by **true class-conditional single-trial causal margins** (ZERO oracle symmetrization, ZERO decoupled 2-trial contrast!) across Live 4ch `Muse 2 EO/EC`, 20-human `PhysioNet` (`muse_4ch` & `64ch`, `EO/EC` & `Rest/MI`, strictly per-subject), Live 4ch `Muse 2 SingleWord`, `50-perm` Shuffled `p ≈ 0.50` Hard Boundary, and isotropic White Noise:
    - **Key Physical Discovery (R1 Audit → R2 Fix):** Reporting raw unrandomized causal readout honestly exposes severe cross-subject threshold-bias false-commit collapse (`18.2%–19.1%` on biased Muse 2 nulls, `44.0%–54.7%` on uncalibrated cross-subject PhysioNet). Introducing physically implementable **blind randomized probe polarity `π_{j,t} ~ Uniform({-1, +1})`** (100% blind, zero oracle, exact `E[π · vote] = 0` for any constant bias at chance) suppresses ALL null false commits strictly below `< 5.0%` (`Shuf50`: `3.0%` at `r=4`, `1.4%` at `r=8`; `SingleWord`: `2.2%` / `0.0%`; `WhiteNoise`: `1.2%` / `0.3%`) while reaching `90.9%` exact binary / `97.1%` single-trial graded precision on Live `Muse 2 EO/EC` `r = 4` (`81.7%` / `89.5%` at `r = 8`, `cos = +0.915 / +0.908`) and `75.9%` / `67.6%` on 20-human `PhysioNet 4ch EO/EC`!
  - **Part C (`Edge 26d` — `FoldCoreArchive` Personal Adaptation vs. Stateless Frozen Baseline):**
    - **C1 (Personal Anisotropic EEG Noise Whitening — Honest Real-EEG OOS Null):** Tests unified `reg_frac = 0.05` across BOTH Broadband RMS and `8–30 Hz` Log-Alpha/Beta bandpower on Live `Muse 2 4ch` and 20-human `PhysioNet` (`muse_4ch` & `64ch`). Confirms `Edge 26d`'s in-sample Lagrange identity (`1.07×–3.05×` theoretical SNR gain), while documenting honestly that held-out single-subject diagonal whitening yields no significant OOS AUC lift (all AUC `p_holm8 = 1.0`, family-8 minimum `p_holm8 = 0.657`; raw Muse 2 RMS regresses `0.710 → 0.592` due to frontal blink outliers, whereas `8–30 Hz` Log-Alpha/Beta jumps baseline AUC cleanly `0.710 → 0.887` Muse 2, `0.764 → 0.824` Phys4ch, `0.837 → 0.900` Phys64ch and remains stable `0.8867 → 0.8856`).
    - **C2 (Causal `FoldCoreArchive` Personal Basin Memory + `Gate 18` `O(16)` Portability):** Strictly causal chronological vault (`0..i-1` queried solely by noisy OOS tick-0 cues) achieves `90.9%` causal recall, exploratory non-significant speedup trend (`phi0: 1.107 → 1.033 rad`, ticks `4.86 → 4.68`, `p_holm4 = 0.237–0.411` on `n = 66`), and exact `Gate 18` improper-reflection (`det Q = -1`) cross-headset portability (`max_err = 5.6e-16`).
  - **Part D (`Edge 26b–26c` — Swappable `ReadoutAdapter` Text Diffusion Showcase & Unedited Gallery):** Drives BOTH `LivingMind_Wave14A_ZeroNN` (100% Zero-NN) and `FrozenGPT2_124M_StaticManifoldHarness` (quarantined `dK/dt = 0` pure-NumPy `safetensors.numpy` base prior, ZERO `torch`/`transformers`, apples-to-apples `beam_width = 2`, `Edge 20b/c` Strike Depression, z-score/clip, `markup_ban`, hanging-end cleanup, active-path-only telemetry) from the EXACT SAME hybrid closed-loop trajectories (Tang OOS target `z_*` representing simulated user intent + 1D blind randomized-polarity Muse 2 votes + strictly blind `CLR` latch: `19/24 = 79.2%` genuinely locked at mean `9.84` ticks; global `max_skeleton_kl ≤ 3.05e-16`), cleanly separating `Strictly_CLR_Gated_FailClosed` (`5/24` un-locked segments fail closed to `kappa = 0.0`), `Horizon_T14_ForcedGainFallback`, stratified locked-only `19/24` subset, `Drifted_150deg_LiveCLR_FailClosed` (`K = 0.054, kappa = 0.0` vs clean synced positive control `K = 1.174, kappa = 2.0`), and `Shuffled_p050_LiveCLR_FailClosed`. Unedited verbatim trajectories archived in `PILOT_K10_PHASE_DIFFUSION_GALLERY.md`.

### Phase 3 Framing Note — Quarantined Static Fluency Harness (`dK/dt = 0`)
- **Strict Epistemic Framing:** The frozen `GPT-2 124M` adapter (`dK/dt = 0`, integrated directly into `Pilot K10` Part D) is **NOT** the thinking mind and is **never** fine-tuned or trained; it runs strictly offline via pure-NumPy `safetensors.numpy` (zero `torch`, zero `transformers`) coupled solely through the identical pure-physics `Edge 23` 128-fiber Legendre KL-budget solver so we can benchmark fluent low-PPL (`46.0` prior / `80.2` strictly CLR-gated / `112.8` forced horizon) verbalization alongside current pure-physics `Wave 14A` (`253.9` prior / `446.4` CLR-gated / `517.9` horizon) using the exact same Zero-NN Phase-Space Oscillator + Brain Coupler.

### Phase 4 — Live 4-Channel Muse 2 "Reading-as-Writing" Hardware Probe (`muse_studio/`)
- **Builds directly on:** `experiments/zero_nn_eeg_manifold/muse_studio/` (`muse_engine.py`, `server.py`, `static/`).
- **Two Concrete Milestones (Real Human Wearing Real Muse 2):**
  1. **2-Minute Fixed-Gaze Resonance Calibration Probe (`HYPOTHESIS` test with explicit kill condition):** Presents stationary centered clauses (zero eye-scanning saccades!) that either match or clash with a user-held target idea. Measures real causal cross-validated single-tick `p` on `AF7/AF8/TP9/TP10` for:
     - *(a) Purely involuntary reading resonance (`N400 / ErrP`)* — **Kill condition:** if strictly causal `p ≤ 0.55` across sessions, conclude honestly that forehead 4ch EEG cannot drive purely involuntary reading resonance without a midline sensor (`Cz/Pz`) and use Mode (b);
     - *(b) Gentle voluntary micro-shift steering (relax/allow = lock, subtle mental focus/MI = morph)* — expected `p ≈ 0.69–0.77` based on Pilot K9.
  2. **Live Interactive Morphing-Clause UI:** Stationary single-clause canvas showing real-time phase-space diffusion + live `CLR` lock gauge ($K(t) / K_{\text{lock}}$) + anchor-calibration ring (`Edge 25a–25b`), crystallizing confirmed clauses into a flowing paragraph.

### Phase 5 — `Language 4` Drop-In Upgrade & Unified Manuscript
- **Drop-In Swap:** The moment `Language 4` delivers low-PPL (`< 80`) pure-physics prose on the unified Living Mind organism, plug it directly into the `ReadoutAdapter` slot with **zero changes** to `Edges 24–26` or the brain coupler — achieving end-to-end **100% Zero-NN, Native Phase-Space, Fluent Brain-Steered Writing**.
- **Publication & Sync:** Merge audited worktree branches upon explicit user approval, sync `site/` via `make site-all` + `make site-check`, and compile the complete `Edges 23–26` + `Pilots K6–K10` paper with equal-footing honest negatives.

---

## 4. Pre-Registered Kill Conditions & Non-Negotiable Guardrails

| Component | Falsification / Kill Condition | Verified Status & Honest Action |
|---|---|---|
| **Lean `Edge 26`** | Any `sorry`, custom axiom, or unclosed Cold Adversarial Lean Referee `P0/P1`. | **PASSED (`wt-foundation-bci-k6 @ 086395970`, R2 APPROVED):** `0 sorry`, `0` custom axioms, `spine_law_strict 3/3` on `Edge 26c`. |
| **Phase-Space Diffusion (`K10` Part A)** | Draft-anchored diffusion fails to beat open-loop echo control or fails to stall at `p = 0.50` shuffled boundary. | **PASSED (R2 K10):** `cos = +1.0000` (`+0.904` with noisy Muse 2) vs `17.23×` echo blowup (`p_holm4 ≤ 6.4e-10`), `max_leak ≤ 8.0e-16`. |
| **Living `CLR` Latch (`K10` Part B & D)** | White noise, shuffled `p=0.50`, or `150°` uncalibrated drift triggers false commits (`> 5%`) or fails to prune $\kappa_{\text{eff}} \to 0$. | **TRIGGERED IN R1 RAW → RESOLVED VIA BLIND POLARITY `π` IN R2:** Raw unrandomized causal thresholds breached `< 5%` (`18.2%–54.7%` bias collapse, preserved explicitly as diagnostic). Physically implementable blind randomized probe polarity (`π_{j,t} ∈ {-1, +1}`, `t ≥ 5, K_lock = 1.85`) clears `< 5%` across ALL nulls (`Shuf50`: `3.0% / 1.4%`; `SingleWord`: `2.2% / 0.0%`; `WN`: `1.2% / 0.3%`) and prunes `150°` drift / WN to `κ = 0.00` while preserving synced positive control `κ = 2.00`. |
| **Personal Adaptation (`K10` Part C)** | Real-EEG OOS diagonal whitening or `n = 66` causal `FoldCoreArchive` speedup fails significance. | **HONEST NULL / EXPLORATORY PRESERVED:** Part C1 diagonal whitening is an honest OOS null on few-anchor real EEG (all AUC `p_holm8 = 1.0`, family-8 min `p_holm8 = 0.657`, blink-outlier sensitivity on raw RMS resolved by `8–30 Hz` Log-Alpha/Beta); Part C2 shows `90.9%` causal recall + exact `5.6e-16` `Gate 18` portability with exploratory non-significant speedup (`p_holm4 = 0.237–0.411`). |
| **Live Muse 2 Involuntary Resonance (`Phase 4`)** | Strictly causal involuntary reading `p ≤ 0.55` on `AF7/AF8/TP9/TP10`. | **PENDING PHASE 4:** Report honest negative publicly if triggered; deploy gentle micro-shift mode + blind probe-polarity randomization `π` on Muse 2 (and document midline `Cz/Pz` hardware requirement for passive `N400/ErrP`). |
| **Epistemic Hygiene (All Phases)** | Any neural network in coupler, any `MKN-4` or retired `CGAT`, any test-label threshold peeking, or any local workstation path leak. | **PASSED (R2 K10):** `0` NNs in coupler/oscillator/CLR/FoldCore, `0` `torch`/`transformers`, `0` `MKN-4`, `0` `CGAT`, `0` bare `assert`s, `0` workstation path leaks. |

---

## 5. Immediate Next Action

Phases 1–3 (`Edge 26a–26d` Lean proofs `086395970` + `Pilot K10` R2 `APPROVED`) are complete, verbatim audits are archived, and commits live cleanly inside isolated worktrees (`wt-foundation-bci-k6` & `wt-platonic-bci-k6`). Upon explicit user go-ahead, advance directly to **Phase 4 (`muse_studio/` live 2-minute fixed-gaze Muse 2 Reading-as-Writing probe)** incorporating blind probe-polarity randomization (`π_{j,t} ∈ {-1, +1}`), `8–30 Hz` Log-Alpha/Beta features, and live `CLR` crystallization gauge!
